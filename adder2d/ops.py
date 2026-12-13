"""AdderNet layers (L1-distance convolution) with a CUDA fp16x2 fast path.

    y[n][oc][oh][ow] = -sum_{ic,kh,kw} | x[n][ic][oh+kh-P][ow+kw-P] - w[oc][ic][kh][kw] |

Gradients follow the AdderNet paper:
    dY/dX = sum_{oc,kh,kw} hardtanh(W - X) * grad_out          (saturated sign)
    dY/dW = sum_{n,oh,ow}   (X - W) * grad_out                 (full-precision)
"""
import torch
import torch.nn as nn

try:
    import adder2d_cuda as _cuda
except ImportError as _err:  # pragma: no cover
    raise ImportError(
        "adder2d_cuda is not built. Run `pip install -e .` in the repository root, "
        "or set TORCH_CUDA_ARCH_LIST for older toolkits (see README)."
    ) from _err


def adder2d_function(x: torch.Tensor, w: torch.Tensor, stride: int = 1, padding: int = 0):
    """Functional AdderNet (no autograd)."""
    if stride != 1 or padding != 0:
        # the fast path supports any padding but only stride 1; the generic fallback
        # inside the extension handles the rest
        pass
    return _cuda.forward(x, w, stride, padding, padding)


class Adder2dFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, stride, padding, eta):
        ctx.save_for_backward(x, w)
        ctx.stride = stride
        ctx.padding = padding
        ctx.eta = eta
        return _cuda.forward(x, w, stride, padding, padding)

    @staticmethod
    def backward(ctx, grad_out):
        x, w = ctx.saved_tensors
        grad_out = grad_out.contiguous()

        grad_x = _cuda.backward_input(grad_out, x, w, ctx.stride, ctx.padding, ctx.padding)

        # grad_w = sum (X - W) * g  ==  conv2d_weight(X, g) - W * sum_{n,oh,ow} g
        # This is an exact algebraic rewrite; the first term runs on cuDNN.
        grad_w = torch.nn.grad.conv2d_weight(
            x, w.shape, grad_out, stride=ctx.stride, padding=ctx.padding
        )
        gsum = grad_out.sum(dim=(0, 2, 3))
        grad_w = grad_w - w * gsum[:, None, None, None]

        if ctx.eta is not None:
            # adaptive learning-rate scaling (AdderNet paper, Eq. 7)
            grad_w = ctx.eta * (grad_w.numel() ** 0.5) / (grad_w.norm() + 1e-12) * grad_w
        return grad_x, grad_w, None, None, None


class Adder2d(nn.Module):
    """Drop-in replacement for nn.Conv2d with the L1 (adder) kernel."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 bias=False, eta=None):
        super().__init__()
        if bias:
            raise NotImplementedError("bias is not part of the AdderNet layer; use BN instead")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.eta = eta
        # same init as the AdderNet reference implementation
        self.adder = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
            * (2.0 / (in_channels * kernel_size * kernel_size)) ** 0.5 + 1e-2
        )

    def forward(self, x):
        return Adder2dFunction.apply(x, self.adder, self.stride, self.padding, self.eta)

    def extra_repr(self):
        return (f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
                f"stride={self.stride}, padding={self.padding}")
