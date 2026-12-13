#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

extern "C" {
int  padded_stride(int IW, int PW);
void wtransform_launch(const float* w, __half* wh, int OC, int IC, int KH, int KW, cudaStream_t s);
void pad_convert_launch(const float* x, __half* xp, int B, int IC, int IH, int IW, int PH, int PW,
                        cudaStream_t s);
void adder_generic_launch(const float* x, const float* w, float* y, int B, int IC, int IH, int IW,
                          int OC, int OH, int OW, int KH, int KW, int SH, int SW, int PH, int PW,
                          cudaStream_t s);
int  forward_plan(int KH, int KW, int IH, int IW, int OH, int OW, int IC, int OC,
                  int SH, int SW, int PH, int PW, int* cfg);
void adder_forward_launch(int cfg, const __half* xp, const __half* wh, float* y, int B, int IC,
                          int IHp, int IWs, int OC, int OH, int OW, cudaStream_t s);

void gtrans_launch(const float* g, __half* gp, int B, int OC, int OH, int OW, int GH, int GWS,
                   int offR, int offC, cudaStream_t s);
void gi_generic_launch(const float* x, const float* w, const float* g, float* gi, int B, int IC,
                       int IH, int IW, int OC, int OH, int OW, int KH, int KW, int SH, int SW,
                       int PH, int PW, cudaStream_t s);
int  gi_plan(int IC, int OC, int IW, int SH, int SW, int PH, int PW);
void gi_fast_launch(int plan, const __half* xp, const __half* wh, const __half* gp, float* gi,
                    int B, int IC, int IHp, int IWs, int OC, int IH, int IW, int GH, int GWS,
                    cudaStream_t s);
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
static torch::Tensor transform_weight(torch::Tensor w) {
    TORCH_CHECK(w.is_cuda() && w.dim() == 4 && w.scalar_type() == at::kFloat,
                "w must be a fp32 CUDA tensor [OC][IC][KH][KW]");
    w = w.contiguous();
    int OC = w.size(0), IC = w.size(1), KH = w.size(2), KW = w.size(3);
    auto wh = torch::empty({IC, KH, KW, OC}, w.options().dtype(at::kHalf));
    wtransform_launch(w.data_ptr<float>(), reinterpret_cast<__half*>(wh.data_ptr<at::Half>()),
                      OC, IC, KH, KW, at::cuda::getCurrentCUDAStream());
    return wh;
}

static torch::Tensor pad_convert(torch::Tensor x, int64_t PH, int64_t PW) {
    x = x.contiguous();
    int B = x.size(0), IC = x.size(1), IH = x.size(2), IW = x.size(3);
    int IHp = IH + 2 * (int)PH;
    int IWs = padded_stride(IW, (int)PW);
    auto xp = torch::empty({B, IC, IHp, IWs}, x.options().dtype(at::kHalf));
    pad_convert_launch(x.data_ptr<float>(), reinterpret_cast<__half*>(xp.data_ptr<at::Half>()),
                       B, IC, IH, IW, (int)PH, (int)PW, at::cuda::getCurrentCUDAStream());
    return xp;
}

// ---------------------------------------------------------------------------
// forward:  y = -sum |x - w|   (AdderNet layer)
// ---------------------------------------------------------------------------
static torch::Tensor forward(torch::Tensor x, torch::Tensor w,
                             int64_t stride, int64_t pad_h, int64_t pad_w) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 4 && x.scalar_type() == at::kFloat, "x must be fp32 NCHW");
    TORCH_CHECK(w.is_cuda() && w.dim() == 4 && w.scalar_type() == at::kFloat, "w must be fp32 [OC][IC][KH][KW]");
    x = x.contiguous(); w = w.contiguous();
    int B = x.size(0), IC = x.size(1), IH = x.size(2), IW = x.size(3);
    int KH = w.size(2), KW = w.size(3), OC = w.size(0);
    int OH = (IH + 2 * (int)pad_h - KH) / (int)stride + 1;
    int OW = (IW + 2 * (int)pad_w - KW) / (int)stride + 1;
    auto y = torch::empty({B, OC, OH, OW}, x.options());
    auto s = at::cuda::getCurrentCUDAStream();

    int cfg = -1;
    bool fast = forward_plan(KH, KW, IH, IW, OH, OW, IC, OC, (int)stride, (int)stride,
                             (int)pad_h, (int)pad_w, &cfg);
    if (fast) {
        auto wh = transform_weight(w);
        auto xp = pad_convert(x, pad_h, pad_w);
        adder_forward_launch(cfg, reinterpret_cast<const __half*>(xp.data_ptr<at::Half>()),
                             reinterpret_cast<const __half*>(wh.data_ptr<at::Half>()),
                             y.data_ptr<float>(), B, IC, xp.size(2), xp.size(3), OC, OH, OW, s);
    } else {
        adder_generic_launch(x.data_ptr<float>(), w.data_ptr<float>(), y.data_ptr<float>(),
                             B, IC, IH, IW, OC, OH, OW, KH, KW, (int)stride, (int)stride,
                             (int)pad_h, (int)pad_w, s);
    }
    AT_CUDA_CHECK(cudaGetLastError());
    return y;
}

// ---------------------------------------------------------------------------
// backward wrt input:
//   grad_in = sum_{oc,kh,kw} hardtanh(W - X) * G
// (grad_w is computed in Python with torch.nn.grad.conv2d_weight + a correction,
//  see adder2d/ops.py)
// ---------------------------------------------------------------------------
static torch::Tensor backward_input(torch::Tensor g, torch::Tensor x, torch::Tensor w,
                                    int64_t stride, int64_t pad_h, int64_t pad_w) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.dim() == 4, "x must be fp32 NCHW");
    TORCH_CHECK(g.is_cuda() && g.scalar_type() == at::kFloat && g.dim() == 4, "g must be fp32 NCHW");
    TORCH_CHECK(w.dim() == 4, "w must be [OC][IC][KH][KW]");
    x = x.contiguous(); g = g.contiguous(); w = w.contiguous();
    int B = x.size(0), IC = x.size(1), IH = x.size(2), IW = x.size(3);
    int OC = g.size(1), OH = g.size(2), OW = g.size(3);
    int KH = w.size(2), KW = w.size(3);
    auto gi = torch::empty_like(x);
    auto s = at::cuda::getCurrentCUDAStream();

    bool fast = (KH == 3 && KW == 3 && stride == 1);
    if (fast) fast = gi_plan(IC, OC, IW, 1, 1, (int)pad_h, (int)pad_w) > 0;
    if (fast) {
        auto wh = transform_weight(w);
        auto xp = pad_convert(x, pad_h, pad_w);
        int GH = IH + 2;
        int GWS = padded_stride(IW, 1);
        auto gp = torch::empty({B, GH, GWS, OC}, x.options().dtype(at::kHalf));
        gtrans_launch(g.data_ptr<float>(), reinterpret_cast<__half*>(gp.data_ptr<at::Half>()),
                      B, OC, OH, OW, GH, GWS, /*offR=*/1, /*offC=*/1, s);
        int plan = gi_plan(IC, OC, IW, 1, 1, (int)pad_h, (int)pad_w);
        gi_fast_launch(plan, reinterpret_cast<const __half*>(xp.data_ptr<at::Half>()),
                       reinterpret_cast<const __half*>(wh.data_ptr<at::Half>()),
                       reinterpret_cast<const __half*>(gp.data_ptr<at::Half>()),
                       gi.data_ptr<float>(), B, IC, xp.size(2), xp.size(3), OC, IH, IW, GH, GWS, s);
    } else {
        gi_generic_launch(x.data_ptr<float>(), w.data_ptr<float>(), g.data_ptr<float>(),
                          gi.data_ptr<float>(), B, IC, IH, IW, OC, OH, OW, KH, KW,
                          (int)stride, (int)stride, (int)pad_h, (int)pad_w, s);
    }
    AT_CUDA_CHECK(cudaGetLastError());
    return gi;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward, "AdderNet forward: y = -sum|x-w| (fp16x2 fast path)");
    m.def("backward_input", &backward_input, "AdderNet grad wrt input");
    m.def("transform_weight", &transform_weight, "weight layout transform (fp32 -> fp16 [ic][kh][kw][oc])");
    m.def("pad_convert", &pad_convert, "pad + fp16 convert the input");
}
