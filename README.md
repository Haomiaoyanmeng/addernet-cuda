# AdderNet-CUDA

**English** | [简体中文](README.zh-CN.md)

> Open-sourced an all-addition neural-network acceleration library: <https://github.com/Haomiaoyanmeng/addernet-cuda>

AdderNet ([CVPR 2020](https://arxiv.org/abs/1912.13200)) is a neural network that replaces multiplication with addition — I first noticed it in my first year of PhD studies. Unfortunately, the authors pointed out at the time that there was no corresponding acceleration library (they implemented it in a naive PyTorch way, and it is very slow).

It felt very interesting back then, so, with a learning attitude, I hand-built a CUDA kernel for the all-addition neural network myself. It was 4× faster than the PyTorch naive version (probably the fastest all-addition kernel on the internet at the time), but still about 30× slower than the baseline (an ordinary convolution of the same size in PyTorch).

Until recently, as agents became stronger and stronger, I thought I would try to optimize the things I had not managed before. Two or three rounds of iteration basically reached the iteration ceiling (more than 20× faster than my old version, around 1.4× of the baseline), so I have two fairly natural conclusions for the teachers here to criticize:

1. This directly pronounces the death sentence on AdderNet's application on GPUs. Although the all-addition network turns multiplication into addition, GPUs have no optimization for fp32 addition — addition and multiplication cost the same cycles — but this network has more computation steps (absolute value, negative sign). On edge FPGAs, however, quantization + all-addition can still have a significant advantage.
2. AI Infra will quickly develop from general-purpose to customized and specialized, and industries whose code is completely closed-loop and whose feedback is completely explicit will quickly be replaced by AI (the same situation as mathematics), becoming an era of big applications for ordinary people!

---

Fast CUDA kernels for **AdderNet** — the ℓ1-distance convolution from
[*AdderNet: Do We Really Need Multiplications in Deep Learning?*](https://arxiv.org/abs/1912.13200):

```
y[n][oc][oh][ow] = -Σ_{ic,kh,kw} | x[n][ic][oh+kh-P][ow+kw-P] - w[oc][ic][kh][kw] |
```

The kernel replaces every multiply-accumulate of a convolution with an
**absolute difference and an add**, and runs them as fp16x2 SIMD
(`|x−w|` compiles to exactly two `HADD2` instructions per two elements).

## Results (RTX 4090, PyTorch 1.13 + CUDA 11.7, fp32 in/out, `B=10, 256→256, 64×64, k3s1p1`)

| Implementation | Forward | grad_in | grad_w |
|---|---|---|---|
| PyTorch-native AdderNet (`unfold` + `torch.cdist`) | **104.2 ms** | — | — |
| Reference CUDA kernel (naive, 1 thread/output) | 25.3 ms | 115.1 ms | 36.5 ms |
| **this library** (end-to-end, incl. layout passes) | **1.35 ms** | **2.50 ms** | **0.77 ms** |
| this library (forward kernel only) | 1.25 ms | — | — |
| cuDNN `F.conv2d` fp32 (different op — see below) | 0.86 ms | 1.56 ms (both grads) | — |

So it is **~76× faster** than the only PyTorch-native AdderNet implementation and
**~20× / 45× / 48×** faster than the reference CUDA kernels.

### Why it does not beat cuDNN convolution

* Both operations have the **same arithmetic floor** (0.586 ms here): one
  `FFMA` per MAC versus one `HADD2` per element pair. Our kernel reaches 47 %
  of that floor; cuDNN reaches 68 %.
* The gap is in the **load path**, not the math: the weights of an adder layer
  are shared by every pixel, so a warp's 32 lanes request the same 16 B and the
  LSU charges the full 512 B request (4 wavefronts per load), whereas cuDNN's
  implicit-GEMM tiles read distinct, fully used 16 B chunks and double-buffer
  the shared-memory→register traffic.
* Even a perfect adder kernel could only *tie* a tensor-core convolution:
  multiplication-based conv can use TF32 tensor cores (measured 0.58 ms for
  im2col+matmul on this GPU), while `abs` before the reduction cannot be
  expressed as a matmul. The benefit of all-addition networks (energy/area)
  is on ASICs and CPUs, not on GPUs where FFMA and HADD2 share the same pipe.

## Install

```bash
pip install -e .
```

The extension is built with `torch.utils.cpp_extension`. If your CUDA toolkit
is older than 11.8 and your GPU is newer than the toolkit knows, set

```bash
TORCH_CUDA_ARCH_LIST="8.6+PTX" pip install -e .
```

(`setup.py` tries to pick a working architecture automatically.)

## Usage

```python
import torch
from adder2d import Adder2d, Adder2dFunction, adder2d_function

# as a layer
layer = Adder2d(256, 256, kernel_size=3, stride=1, padding=1).cuda()
y = layer(x)                      # y = -Σ|x - w|,  gradients wired through autograd

# functional (with autograd)
y = Adder2dFunction.apply(x, w, 1, 1, None)

# inference only
y = adder2d_function(x, w, stride=1, padding=1)
```

Backward follows the AdderNet paper:

```
dY/dX = Σ hardtanh(W - X) * grad_out          (saturated sign, fp16x2 kernel)
dY/dW = Σ (X - W) * grad_out                  (full precision)
```

`dY/dW` is computed exactly as `conv2d_weight(X, g) - W * Σg` (cuDNN) —
an algebraic rewrite of the same sum. `eta` enables the paper's adaptive
learning-rate scaling (Eq. 7) when set to a float.

Supported fast paths: 3×3 kernel, stride 1, any padding, `IC % 16 == 0`,
`OC % 64 == 0`, `IW % 4 == 0`, fp32 NCHW activations. Everything else falls
back to a correct fp32 kernel inside the extension.

## Design

Forward (`csrc/adder_forward.cu`)

* input converted to fp16 and zero-padded **once**, so the inner loop has no
  bounds checks and no type conversions;
* weights transformed to half `[ic][kh][kw][oc]` and staged into shared memory
  with `cp.async` double buffering;
* register tile: `RM=8` pixels × `RN=8` channels per thread (`RM=4/RN=16` when
  the row width is not a multiple of 8);
* `HADD2` reduction, half2 chunk sums flushed into fp32 masters every 16 input
  channels.

Backward (`csrc/adder_backward.cu`)

* `grad_out` transposed to fp16 NHWC with the spatial padding folded in, so the
  inner loop is branch-free (`HADD2 sub`, `HMNMX2 clamp ×2`, `HFMA2 accumulate`);
* the oc reduction is split across lanes and combined with `__shfl_down_sync`;
* one block covers `ICB=8` input-channel planes with the same pixel tile, so the
  ic-independent `grad_out` reads are reused 8×.

The full experimental history (50+ configurations, ablations, and the ideas that
did **not** work) is in [`docs/OPTIMIZATION_LOG.md`](docs/OPTIMIZATION_LOG.md) (Chinese).

## Precision

`|x−w|` is computed in fp16 and accumulated in half2 per 16-channel chunk,
then flushed into fp32 accumulators. Max relative error vs an fp64 reference is
typically ~1e-4 and worst case ~5e-3 for the 2304-term sums. For higher accuracy,
lower `KC` in `adder_forward.cu` (e.g. 8 instead of 16).

Note that `torch.cdist(p=1)` itself has ~48 % error at K=2304 — use the
unfold-difference reference in `tests/` instead.

## Repository layout

```
csrc/            CUDA kernels + pybind bindings
adder2d/         python package (autograd Function + nn.Module)
tests/           correctness tests (forward, grad_in, grad_w)
benchmarks/      timing vs conv2d and the PyTorch AdderNet reference
docs/            optimization log
```

## Credits

The AdderNet algorithm and the reference implementation are from
Hanting Chen et al., *AdderNet: Do We Really Need Multiplications in Deep
Learning?*, CVPR 2020 ([arXiv:1912.13200](https://arxiv.org/abs/1912.13200),
[official code](https://github.com/huaweinoah/AdderNet)).

## License

MIT — see [LICENSE](LICENSE).
