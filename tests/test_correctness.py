"""Correctness tests: forward, grad_in, grad_w against exact unfold-based references.

Runs with pytest (`pytest tests/`) or standalone (`python tests/test_correctness.py`).
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import adder2d_cuda as ext  # noqa: E402
from adder2d import Adder2d, Adder2dFunction  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def ref_forward(x, w, stride=1, pad=1):
    N, C, H, W = x.shape
    OC, IC, KH, KW = w.shape
    xu = F.unfold(x, (KH, KW), padding=pad, stride=stride)          # [N, C*KH*KW, L]
    wl = w.reshape(OC, -1)
    out = -(xu.unsqueeze(1) - wl[None, :, :, None]).abs().sum(2)     # [N, OC, L]
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1
    return out.view(N, OC, OH, OW)


def ref_grad_in(x, w, g, pad=1):
    N, C, H, W = x.shape
    OC, IC, KH, KW = w.shape
    xu = F.unfold(x, (KH, KW), padding=pad)
    L = xu.shape[-1]
    X = xu.view(N, C, KH * KW, L)
    gflat = g.reshape(N, OC, L)
    wflat = w.reshape(OC, IC, KH * KW)
    prods = []
    for k in range(KH * KW):
        xk = X[:, :, k, :]
        wk = wflat[:, :, k]
        ht = torch.clamp(wk[None, :, :, None] - xk[:, None, :, :], -1., 1.)
        prods.append((ht * gflat[:, :, None, :]).sum(1))
    stacked = torch.stack(prods, dim=2).reshape(N, C * KH * KW, L)
    return F.fold(stacked, output_size=(H, W), kernel_size=(KH, KW), padding=pad)


def ref_grad_w(x, w, g, pad=1):
    N, C, H, W = x.shape
    OC, IC, KH, KW = w.shape
    xu = F.unfold(x, (KH, KW), padding=pad)
    L = xu.shape[-1]
    X = xu.view(N, C, KH * KW, L)
    gflat = g.reshape(N, OC, L)
    wflat = w.reshape(OC, IC, KH * KW)
    out = torch.zeros_like(wflat)
    for k in range(KH * KW):
        out[:, :, k] = torch.einsum("ncl,nol->oc", X[:, :, k, :], gflat) \
            - wflat[:, :, k] * gflat.sum(-1).sum(0)[:, None]
    return out.view(OC, IC, KH, KW)


def _rel(a, b):
    return (a - b).abs().max().item() / (b.abs().max().item() + 1e-12)


def test_forward():
    cases = [
        (2, 16, 64, 16, 16),   # RM=8 fast path
        (2, 16, 64, 12, 12),   # RM=4 fast path (OW % 8 != 0)
        (1, 8, 64, 10, 10),    # OW % 4 != 0 -> generic fallback
    ]
    for (B, IC, OC, H, W) in cases:
        torch.manual_seed(0)
        x = torch.randn(B, IC, H, W, device=DEV) * 0.5
        w = torch.randn(OC, IC, 3, 3, device=DEV) * 0.1
        y = ext.forward(x, w, 1, 1, 1)
        ref = ref_forward(x, w, 1, 1)
        rel = _rel(y, ref)
        assert rel < 5e-3, f"forward {B},{IC},{OC},{H},{W}: rel={rel}"


def test_forward_generic_stride():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 13, 13, device=DEV)
    w = torch.randn(16, 8, 3, 3, device=DEV) * 0.1
    y = ext.forward(x, w, 2, 1, 1)
    ref = ref_forward(x, w, 2, 1)
    assert _rel(y, ref) < 1e-4


def test_backward_input():
    cases = [(2, 16, 64, 16, 16), (2, 32, 128, 12, 12)]
    for (B, IC, OC, H, W) in cases:
        torch.manual_seed(0)
        x = torch.randn(B, IC, H, W, device=DEV) * 0.5
        w = torch.randn(OC, IC, 3, 3, device=DEV) * 0.1
        g = torch.randn(B, OC, H, W, device=DEV)
        gi = ext.backward_input(g, x, w, 1, 1, 1)
        ref = ref_grad_in(x, w, g, 1)
        rel = _rel(gi, ref)
        assert rel < 5e-3, f"grad_in {B},{IC},{OC},{H},{W}: rel={rel}"


def test_backward_input_generic():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 10, 10, device=DEV) * 0.5
    w = torch.randn(16, 8, 3, 3, device=DEV) * 0.1
    g = torch.randn(2, 16, 10, 10, device=DEV)
    gi = ext.backward_input(g, x, w, 1, 1, 1)
    ref = ref_grad_in(x, w, g, 1)
    assert _rel(gi, ref) < 1e-4


def test_autograd_and_grad_w():
    torch.manual_seed(0)
    B, IC, OC, H, W = 2, 16, 64, 12, 12
    x = (torch.randn(B, IC, H, W, device=DEV) * 0.5).requires_grad_(True)
    w = (torch.randn(OC, IC, 3, 3, device=DEV) * 0.1).requires_grad_(True)
    g = torch.randn(B, OC, H, W, device=DEV)
    y = Adder2dFunction.apply(x, w, 1, 1, None)
    gx, gw = torch.autograd.grad(y, (x, w), g)
    assert _rel(gx, ref_grad_in(x.detach(), w.detach(), g, 1)) < 5e-3
    assert _rel(gw, ref_grad_w(x.detach(), w.detach(), g, 1)) < 1e-3


def test_module():
    torch.manual_seed(0)
    layer = Adder2d(16, 64, 3, stride=1, padding=1).to(DEV)
    x = torch.randn(2, 16, 16, 16, device=DEV, requires_grad=True)
    y = layer(x)
    y.sum().backward()
    assert x.grad is not None and layer.adder.grad is not None


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL {name}: {e}")
    sys.exit(1 if failed else 0)
