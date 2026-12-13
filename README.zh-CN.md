# AdderNet-CUDA

[English](README.md) | **简体中文**

开源了一个全加神经网络加速库  https://github.com/Haomiaoyanmeng/addernet-cuda

全加神经网络是我在博一就关注到的一种可以将乘法替换成加法的神经网络（Addernet CVPR 2020），但可惜作者当时也指出来没有对应的加速库。（作者用pytorch naive的方式实现，非常慢）

当时感觉很有意思，本着学习的态度自己手搓了一个全加神经网络cuda核，比pytorch naive快了4倍（应该是当时全网最快的全加核），但是依然比baseline（pytorch等大小的普通卷积）慢了30倍左右

直到最近agent越来越强，想着尝试优化下之前没做到的事情，两三轮迭代差不多就到了迭代上限情况（比我快二十多倍，baseline的1.4倍左右），所以我有两个比较自然的结论想法以供列表的老师批评

1.这直接宣判的Addernet在GPU上应用的死刑。全加网络尽管把乘法变成了加法，但是GPU没有针对fp32的加法优化，加和乘时钟一样，但是这个网络的计算步骤更多（绝对值、负号）。不过在端侧FPGA上，量化+全加还是能有显著的优势的。

2.AI Infra会很快从通用变成定制专用化的发展，并且这个代码完全闭环，反馈完全明确的行业会很快被ai替代掉（和数学处境一样），变成普通人的大应用时代！

---

面向 **AdderNet**（ℓ1 距离卷积，出自
[*AdderNet: Do We Really Need Multiplications in Deep Learning?*](https://arxiv.org/abs/1912.13200)）的快速 CUDA 核：

```
y[n][oc][oh][ow] = -Σ_{ic,kh,kw} | x[n][ic][oh+kh-P][ow+kw-P] - w[oc][ic][kh][kw] |
```

该核把卷积中的每一次乘加替换为**一次绝对差加一次加法**，并以 fp16x2 SIMD 运行
（每两个元素，`|x−w|` 恰好编译为两条 `HADD2` 指令）。

## 性能结果（RTX 4090，PyTorch 1.13 + CUDA 11.7，fp32 输入/输出，`B=10, 256→256, 64×64, k3s1p1`）

| 实现 | 前向 | grad_in | grad_w |
|---|---|---|---|
| PyTorch 原生 AdderNet（`unfold` + `torch.cdist`） | **104.2 ms** | — | — |
| 参考 CUDA 核（朴素实现，1 线程/输出） | 25.3 ms | 115.1 ms | 36.5 ms |
| **本库**（端到端，含布局转换） | **1.35 ms** | **2.50 ms** | **0.77 ms** |
| 本库（仅前向核） | 1.25 ms | — | — |
| cuDNN `F.conv2d` fp32（不同算子——见下文） | 0.86 ms | 1.56 ms（两个梯度） | — |

因此，它比唯一的 PyTorch 原生 AdderNet 实现快约 **76 倍**，
比参考 CUDA 核快约 **20 / 45 / 48 倍**。

### 为什么没有超过 cuDNN 卷积

* 两种算子拥有**相同的算术下限**（本场景为 0.586 ms）：每个 MAC 一条 `FFMA`，
  每对元素一条 `HADD2`。我们的核达到该下限的 47%；cuDNN 达到 68%。
* 差距在**加载路径**而不是数学计算：adder 层的权重被每个像素共享，一个 warp 的
  32 个 lane 请求同一块 16 B，而 LSU 按完整的 512 B 请求计费（每次加载 4 个
  wavefront）；相比之下，cuDNN 的 implicit-GEMM tile 读取的是互不相同、被完全
  用满的 16 B 块，并对共享内存→寄存器的流量做双缓冲。
* 即使一个完美的 adder 核也只能与 tensor-core 卷积**打平**：基于乘法的卷积可以
  使用 TF32 张量核（本 GPU 上 im2col+matmul 实测 0.58 ms），而归约前的 `abs`
  无法表达为矩阵乘。全加网络的优势（能耗/面积）在 ASIC 和 CPU 上，而不在
  FFMA 与 HADD2 共用同一管线的 GPU 上。

## 安装

```bash
pip install -e .
```

该扩展通过 `torch.utils.cpp_extension` 构建。如果你的 CUDA toolkit 早于 11.8，
而 GPU 比 toolkit 认识的更新，请设置：

```bash
TORCH_CUDA_ARCH_LIST="8.6+PTX" pip install -e .
```

（`setup.py` 会尝试自动选择一个可用的架构。）

## 使用

```python
import torch
from adder2d import Adder2d, Adder2dFunction, adder2d_function

# 作为层使用
layer = Adder2d(256, 256, kernel_size=3, stride=1, padding=1).cuda()
y = layer(x)                      # y = -Σ|x - w|，梯度通过 autograd 连接

# 函数式调用（支持 autograd）
y = Adder2dFunction.apply(x, w, 1, 1, None)

# 仅推理
y = adder2d_function(x, w, stride=1, padding=1)
```

反向传播遵循 AdderNet 论文：

```
dY/dX = Σ hardtanh(W - X) * grad_out          （饱和符号，fp16x2 核）
dY/dW = Σ (X - W) * grad_out                  （全精度）
```

`dY/dW` 精确地按 `conv2d_weight(X, g) - W * Σg`（cuDNN）计算——这是对同一个和的
代数改写。当 `eta` 设为浮点数时，会启用论文中的自适应学习率缩放（式 7）。

支持的快速路径：3×3 核、stride 1、任意 padding、`IC % 16 == 0`、
`OC % 64 == 0`、`IW % 4 == 0`、fp32 NCHW 激活。其余情况会回退到扩展内部一个
正确的 fp32 核。

## 设计

前向（`csrc/adder_forward.cu`）

* 输入**一次性**转换为 fp16 并做零填充，因此内层循环没有边界检查、没有类型转换；
* 权重变换为 half 的 `[ic][kh][kw][oc]` 布局，并用 `cp.async` 双缓冲搬入共享内存；
* 寄存器 tile：每线程 `RM=8` 像素 × `RN=8` 通道（当行宽不是 8 的倍数时用
  `RM=4/RN=16`）；
* `HADD2` 归约，half2 分块和每 16 个输入通道刷入一次 fp32 主累加器。

反向（`csrc/adder_backward.cu`）

* `grad_out` 转置为 fp16 NHWC，并把空间 padding 折叠进去，使内层循环无分支
  （`HADD2 sub`、`HMNMX2 clamp ×2`、`HFMA2 accumulate`）；
* oc 维归约拆分到各 lane，再用 `__shfl_down_sync` 合并；
* 一个 block 覆盖 `ICB=8` 个输入通道平面，复用同一像素 tile，使与 ic 无关的
  `grad_out` 读取复用 8 次。

完整的实验历史（50+ 配置、消融实验，以及**没有**奏效的想法）见
[`docs/OPTIMIZATION_LOG.md`](docs/OPTIMIZATION_LOG.md)（中文）。

## 精度

`|x−w|` 用 fp16 计算，每 16 个通道一块在 half2 中累加，然后刷入 fp32 累加器。
与 fp64 参考实现相比，最大相对误差通常约 1e-4，2304 项求和的最坏情况约 5e-3。
如果需要更高精度，调小 `adder_forward.cu` 中的 `KC`（例如用 8 代替 16）。

注意 `torch.cdist(p=1)` 本身在 K=2304 时就有约 48% 的误差——请改用 `tests/`
中的 unfold 差值参考实现。

## 仓库结构

```
csrc/            CUDA 核 + pybind 绑定
adder2d/         Python 包（autograd Function + nn.Module）
tests/           正确性测试（前向、grad_in、grad_w）
benchmarks/      与 conv2d 及 PyTorch AdderNet 参考实现的计时对比
docs/            优化日志
```

## 致谢

AdderNet 算法及参考实现来自 Hanting Chen 等，*AdderNet: Do We Really Need
Multiplications in Deep Learning?*，CVPR 2020（[arXiv:1912.13200](https://arxiv.org/abs/1912.13200)，
[官方代码](https://github.com/huaweinoah/AdderNet)）。

## 许可证

MIT——见 [LICENSE](LICENSE)。
