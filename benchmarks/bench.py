"""Benchmark AdderNet forward / backward against PyTorch baselines.

Run:  python benchmarks/bench.py
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import adder2d_cuda as ext  # noqa: E402
from adder2d import Adder2dFunction  # noqa: E402

DEV = "cuda"


def bench(fn, warmup=20, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    en = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / iters


def torch_adder_reference(x, w, pad=1):
    """The only PyTorch-native AdderNet implementation: unfold + torch.cdist."""
    N, C, H, W = x.shape
    OC = w.shape[0]
    xu = F.unfold(x, (3, 3), padding=pad)
    xcol = xu.permute(1, 2, 0).contiguous().view(xu.size(1), -1)
    out = -torch.cdist(w.reshape(OC, -1), xcol.transpose(0, 1), p=1)
    OH = H + 2 * pad - 2
    OW = W + 2 * pad - 2
    return out.view(OC, N, OH, OW).permute(1, 0, 2, 3).contiguous()


def grad_weight(x, w, g, pad=1):
    gw = torch.nn.grad.conv2d_weight(x, w.shape, g, stride=1, padding=pad)
    return gw - w * g.sum(dim=(0, 2, 3))[:, None, None, None]


CASES = [
    (10, 256, 256, 64, 64),
    (32, 128, 128, 32, 32),
    (64, 64, 64, 56, 56),
    (10, 256, 256, 32, 32),
]

if __name__ == "__main__":
    print(f"{'shape':30s} {'fwd':>8s} {'conv2d':>8s} {'grad_in':>8s} {'grad_w':>8s} {'conv bwd':>9s}")
    for (B, IC, OC, H, W) in CASES:
        x = torch.randn(B, IC, H, W, device=DEV)
        w = torch.randn(OC, IC, 3, 3, device=DEV) * 0.02
        g = torch.randn(B, OC, H, W, device=DEV)

        ms_f = bench(lambda: ext.forward(x, w, 1, 1, 1))
        ms_c = bench(lambda: F.conv2d(x, w, padding=1))
        ms_gi = bench(lambda: ext.backward_input(g, x, w, 1, 1, 1))
        ms_gw = bench(lambda: grad_weight(x, w, g))

        xc = x.clone().requires_grad_(True)
        wc = w.clone().requires_grad_(True)
        yc = F.conv2d(xc, wc, padding=1)
        ms_cb = bench(lambda: torch.autograd.grad(yc, (xc, wc), g, retain_graph=True))

        print(f"B={B:<3d}IC={IC:<3d}OC={OC:<3d}{H}x{W:<4d} "
              f"{ms_f:8.3f} {ms_c:8.3f} {ms_gi:8.3f} {ms_gw:8.3f} {ms_cb:9.3f}")

    # the PyTorch-native adder implementation, for reference (slow: unfold + cdist)
    x = torch.randn(10, 256, 64, 64, device=DEV)
    w = torch.randn(256, 256, 3, 3, device=DEV) * 0.02
    print(f"\nPyTorch AdderNet reference (unfold + cdist): "
          f"{bench(lambda: torch_adder_reference(x, w), warmup=3, iters=10):.1f} ms")
