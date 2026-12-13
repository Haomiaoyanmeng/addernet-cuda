// AdderNet forward kernels.
//
//   y[n][oc][oh][ow] = -sum_{ic,kh,kw} | x[n][ic][oh*S-PH+kh][ow*S-PW+kw] - w[oc][ic][kh][kw] |
//
// Design:
//   * input is converted to fp16 once and zero-padded, so the inner loop has no
//     bounds checks and no type conversion;
//   * weights are transformed to half [ic][kh][kw][oc] and staged into shared
//     memory with cp.async double buffering;
//   * the reduction is done with fp16x2 SIMD: |x-w| compiles to exactly two
//     HADD2 instructions per two elements (abs is folded into the source modifier);
//   * half2 chunk sums are flushed into fp32 master accumulators every KC channels.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cuda_pipeline.h>

#define DEV_INLINE __device__ __forceinline__

// ---------------------------------------------------------------------------
// weight transform: w fp32 [OC][IC][KH][KW]  ->  wh half [IC][KH][KW][OC]
// ---------------------------------------------------------------------------
__global__ void wtransform_kernel(const float* __restrict__ w, __half* __restrict__ wh,
                                  int OC, int IC, int KH, int KW) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = IC * KH * KW * OC;
    if (idx >= total) return;
    int oc  = idx % OC;
    int t   = idx / OC;                 // ic*KH*KW + tap
    int tap = t % (KH * KW);
    int ic  = t / (KH * KW);
    wh[idx] = __float2half_rn(w[(oc * IC + ic) * (KH * KW) + tap]);
}

// ---------------------------------------------------------------------------
// pad + convert: x fp32 [B][IC][IH][IW] -> xp half [B][IC][IHp][IWs]
// rows are padded to a 16B-aligned stride with 8 halfs of slack so the kernel's
// vector loads can over-read safely.
// ---------------------------------------------------------------------------
__global__ void pad_convert_kernel(const float* __restrict__ x, __half* __restrict__ xp,
                                   int IC, int IH, int IW, int IHp, int IWp, int IWs,
                                   int PH, int PW) {
    int n = blockIdx.y;
    long per = (long)IC * IHp * IWp;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < per;
         idx += (long)gridDim.x * blockDim.x) {
        int iwp = idx % IWp;
        int ihp = (idx / IWp) % IHp;
        int ic  = idx / ((long)IWp * IHp);
        int ih = ihp - PH, iw = iwp - PW;
        __half v = __float2half_rn(0.f);
        if (ih >= 0 && ih < IH && iw >= 0 && iw < IW)
            v = __float2half_rn(__ldg(x + ((long)n * IC + ic) * IH * IW + (long)ih * IW + iw));
        xp[((long)n * IC + ic) * IHp * IWs + (long)ihp * IWs + iwp] = v;
    }
}

// ---------------------------------------------------------------------------
// generic fallback: one thread per output element, fp32, any shape/stride/ksize
// ---------------------------------------------------------------------------
__global__ void adder_generic_kernel(const float* __restrict__ x,
                                     const float* __restrict__ w,
                                     float* __restrict__ y,
                                     int B, int IC, int IH, int IW,
                                     int OC, int OH, int OW,
                                     int KH, int KW, int SH, int SW, int PH, int PW) {
    long total = (long)B * OC * OH * OW;
    for (long idx = blockIdx.x * (long)blockDim.x + threadIdx.x; idx < total;
         idx += (long)gridDim.x * blockDim.x) {
        int ow = idx % OW;
        int oh = (idx / OW) % OH;
        int oc = (idx / ((long)OW * OH)) % OC;
        int n  = idx / ((long)OW * OH * OC);
        const float* xb = x + ((long)n * IC) * IH * IW;
        const float* wb = w + (long)oc * IC * KH * KW;
        float acc = 0.f;
        for (int ic = 0; ic < IC; ic++) {
            for (int kh = 0; kh < KH; kh++) {
                int ih = oh * SH - PH + kh;
                for (int kw = 0; kw < KW; kw++) {
                    int iw = (int)ow * SW - PW + kw;
                    float xv = (ih >= 0 && ih < IH && iw >= 0 && iw < IW)
                                   ? xb[(long)ic * IH * IW + ih * IW + iw] : 0.f;
                    acc += fabsf(xv - wb[(ic * KH + kh) * KW + kw]);
                }
            }
        }
        y[idx] = -acc;
    }
}

// ---------------------------------------------------------------------------
// fast kernel (fp16x2, stride 1)
//   RM    pixels per thread (consecutive along w, inside one output row)
//   RN    output channels per thread (paired into RN/2 half2 lanes)
//   NG    oc-groups per block (warps split among groups)
//   KC    input channels per chunk (flush period of the fp32 accumulation)
//   WARPS warps per block
// ---------------------------------------------------------------------------
template <int KH, int KW, int RM, int RN, int NG, int KC, int WARPS>
__global__ void __launch_bounds__(32 * WARPS)
adder_forward_kernel(const __half* __restrict__ xp,     // [B][IC][IHp][IWs]
                     const __half* __restrict__ wh,     // [IC][KH][KW][OC]
                     float* __restrict__ y,             // [B][OC][OH][OW]
                     int IC, int IHp, int IWs, int OC, int OH, int OW) {
    static_assert(RM == 4 || RM == 8 || RM == 16, "RM must be 4/8/16");
    constexpr int WPG = WARPS / NG;                // warps per pixel group
    constexpr int P = 32 * RM * WPG;               // pixels per block
    constexpr int NT = RN * NG;                    // output channels per block
    constexpr int OP = RN / 2;                     // half2 pairs per thread
    constexpr int NX = RM + KW - 1;                // x values needed per row segment
    constexpr int NXP = (NX + 7) / 8 * 8;
    constexpr int RNP = RN < 8 ? 8 : RN;           // per-og smem row padded to 16B
    constexpr int TAPS = NG * RNP;                 // halfs per tap in smem
    constexpr int WSZ = KC * KH * KW * TAPS;       // halfs per smem buffer
    constexpr int CVEC = RN >= 8 ? 8 : RN;         // halfs per cp.async vector (16B / 8B)
    constexpr int NVPO = RN / CVEC;                // vectors per og-row
    constexpr int NCV = KC * KH * KW * NG * NVPO;

    extern __shared__ __half wsm[];
    __half* wbuf[2] = {wsm, wsm + WSZ};

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int og   = warp % NG;
    const int pg   = warp / NG;

    int p0 = blockIdx.x * P + pg * 32 * RM + lane * RM;
    const bool active = (p0 < OH * OW);
    if (!active) p0 = OH * OW - RM;            // clamp: participate in copies, skip stores
    const int ocBase = blockIdx.y * NT + og * RN;
    const int batch  = blockIdx.z;
    const int oh  = p0 / OW;
    const int ow0 = p0 % OW;

    const __half* xb = xp + ((long)batch * IC) * IHp * IWs;
    float* yb = y + ((long)batch * OC) * OH * OW;
    const int oc_blk = blockIdx.y * NT;

    auto load_chunk = [&](int ic0, __half* dst) {
#pragma unroll 1
        for (int v = tid; v < NCV; v += 32 * WARPS) {
            int vi  = v % NVPO;
            int ogi = (v / NVPO) % NG;
            int t   = v / (NVPO * NG);
            long src = ((long)(ic0 + t / (KH * KW)) * KH * KW + (t % (KH * KW))) * OC
                       + oc_blk + ogi * RN + vi * CVEC;
            __pipeline_memcpy_async(dst + (long)t * TAPS + ogi * RNP + vi * CVEC,
                                    wh + src, CVEC * sizeof(__half));
        }
        __pipeline_commit();
    };

    const int NC = IC / KC;
    __half2 acc[RM][OP];
    float2 macc[RM][OP];
#pragma unroll
    for (int p = 0; p < RM; p++)
#pragma unroll
        for (int j = 0; j < OP; j++) macc[p][j] = make_float2(0.f, 0.f);

    load_chunk(0, wbuf[0]);

    for (int c = 0; c < NC; c++) {
        if (c + 1 < NC) load_chunk((c + 1) * KC, wbuf[(c + 1) & 1]);
        __pipeline_wait_prior(c + 1 < NC ? 1 : 0);
        __syncthreads();

        const __half* wc = wbuf[c & 1];
        const __half* wcl = wc + og * RNP;

#pragma unroll
        for (int p = 0; p < RM; p++)
#pragma unroll
            for (int j = 0; j < OP; j++) acc[p][j] = __float2half2_rn(0.f);

        const __half* xcr = xb + (long)(c * KC) * IHp * IWs + (long)oh * IWs + ow0;

        for (int icl = 0; icl < KC; icl++) {
#pragma unroll
            for (int kh = 0; kh < KH; kh++) {
                const __half* xrow = xcr + (long)kh * IWs;
                __half2 xb2[NXP];
                {
                    __half xh[NXP];
                    if (RM == 4) {
                        uint2 v0 = *reinterpret_cast<const uint2*>(xrow);
                        uint2 v1 = *reinterpret_cast<const uint2*>(xrow + 4);
                        *reinterpret_cast<uint2*>(&xh[0]) = v0;
                        *reinterpret_cast<uint2*>(&xh[4]) = v1;
                    } else if (RM == 8) {
                        uint4 v0 = *reinterpret_cast<const uint4*>(xrow);
                        uint4 v1 = *reinterpret_cast<const uint4*>(xrow + 8);
                        *reinterpret_cast<uint4*>(&xh[0]) = v0;
                        *reinterpret_cast<uint4*>(&xh[8]) = v1;
                    } else {
                        uint4 v0 = *reinterpret_cast<const uint4*>(xrow);
                        uint4 v1 = *reinterpret_cast<const uint4*>(xrow + 8);
                        uint4 v2 = *reinterpret_cast<const uint4*>(xrow + 16);
                        *reinterpret_cast<uint4*>(&xh[0]) = v0;
                        *reinterpret_cast<uint4*>(&xh[8]) = v1;
                        *reinterpret_cast<uint4*>(&xh[16]) = v2;
                    }
#pragma unroll
                    for (int t = 0; t < NX; t++) xb2[t] = __half2half2(xh[t]);
                }

#pragma unroll
                for (int kw = 0; kw < KW; kw++) {
                    const __half* wq = wcl + (long)(kh * KW + kw) * TAPS;
#pragma unroll
                    for (int j0 = 0; j0 < OP; j0 += 4) {
                        uint4 wv = *reinterpret_cast<const uint4*>(wq + 2 * j0);
                        __half2 wj[4];
                        wj[0] = reinterpret_cast<__half2*>(&wv)[0];
                        wj[1] = reinterpret_cast<__half2*>(&wv)[1];
                        wj[2] = reinterpret_cast<__half2*>(&wv)[2];
                        wj[3] = reinterpret_cast<__half2*>(&wv)[3];
#pragma unroll
                        for (int jj = 0; jj < 4; jj++) {
                            if (j0 + jj >= OP) break;
#pragma unroll
                            for (int p = 0; p < RM; p++) {
                                acc[p][j0 + jj] = __hadd2(acc[p][j0 + jj],
                                    __habs2(__hsub2(xb2[p + kw], wj[jj])));
                            }
                        }
                    }
                }
            }
            xcr += (long)IHp * IWs;
            wcl += (long)KH * KW * TAPS;
        }

        // flush half2 chunk accumulators into fp32 masters
#pragma unroll
        for (int p = 0; p < RM; p++)
#pragma unroll
            for (int j = 0; j < OP; j++) {
                float2 d = __half22float2(acc[p][j]);
                macc[p][j].x += d.x;
                macc[p][j].y += d.y;
            }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int j = 0; j < OP; j++) {
            const int oc = ocBase + 2 * j;
            float* yp0 = yb + (long)oc * OH * OW + (long)oh * OW + ow0;
            float* yp1 = yb + (long)(oc + 1) * OH * OW + (long)oh * OW + ow0;
#pragma unroll
            for (int p = 0; p < RM; p += 4) {
                float4 v0 = make_float4(-macc[p + 0][j].x, -macc[p + 1][j].x,
                                        -macc[p + 2][j].x, -macc[p + 3][j].x);
                float4 v1 = make_float4(-macc[p + 0][j].y, -macc[p + 1][j].y,
                                        -macc[p + 2][j].y, -macc[p + 3][j].y);
                *reinterpret_cast<float4*>(yp0 + p) = v0;
                *reinterpret_cast<float4*>(yp1 + p) = v1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// host-side launchers
// ---------------------------------------------------------------------------
extern "C" int padded_stride(int IW, int PW) {
    return ((IW + 2 * PW + 8) + 7) / 8 * 8;
}

extern "C" void wtransform_launch(const float* w, __half* wh, int OC, int IC, int KH, int KW,
                                  cudaStream_t s) {
    int total = IC * KH * KW * OC;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    wtransform_kernel<<<blocks, threads, 0, s>>>(w, wh, OC, IC, KH, KW);
}

extern "C" void pad_convert_launch(const float* x, __half* xp, int B, int IC, int IH, int IW,
                                   int PH, int PW, cudaStream_t s) {
    int IHp = IH + 2 * PH;
    int IWp = IW + 2 * PW;
    int IWs = padded_stride(IW, PW);
    long per = (long)IC * IHp * IWp;
    dim3 grid((unsigned)((per + 255) / 256 > 65535 ? 65535 : (per + 255) / 256), B);
    pad_convert_kernel<<<grid, 256, 0, s>>>(x, xp, IC, IH, IW, IHp, IWp, IWs, PH, PW);
}

extern "C" void adder_generic_launch(const float* x, const float* w, float* y,
                                     int B, int IC, int IH, int IW, int OC, int OH, int OW,
                                     int KH, int KW, int SH, int SW, int PH, int PW,
                                     cudaStream_t s) {
    long total = (long)B * OC * OH * OW;
    int threads = 256;
    int blocks = (int)min((long)65535, (total + threads - 1) / threads);
    adder_generic_kernel<<<blocks, threads, 0, s>>>(x, w, y, B, IC, IH, IW, OC, OH, OW,
                                                    KH, KW, SH, SW, PH, PW);
}

template <int KH, int KW, int RM, int RN, int NG, int KC, int WARPS>
static void launch_forward(const __half* xp, const __half* wh, float* y,
                           int B, int IC, int IHp, int IWs, int OC, int OH, int OW,
                           cudaStream_t s) {
    constexpr int P = 32 * RM * WARPS / NG;
    constexpr int NT = RN * NG;
    constexpr int SMEM = 2 * KC * KH * KW * (NG * (RN < 8 ? 8 : RN)) * sizeof(__half);
    dim3 grid((OH * OW + P - 1) / P, OC / NT, B);
    if (SMEM > 48 * 1024)
        cudaFuncSetAttribute(adder_forward_kernel<KH, KW, RM, RN, NG, KC, WARPS>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    adder_forward_kernel<KH, KW, RM, RN, NG, KC, WARPS>
        <<<grid, 32 * WARPS, SMEM, s>>>(xp, wh, y, IC, IHp, IWs, OC, OH, OW);
}

// Returns 1 and sets *cfg if the fast path can handle this shape.
extern "C" int forward_plan(int KH, int KW, int IH, int IW, int OH, int OW, int IC, int OC,
                            int SH, int SW, int PH, int PW, int* cfg) {
    if (KH != 3 || KW != 3) return 0;
    if (SH != 1 || SW != 1) return 0;
    if (OW % 4 != 0) return 0;
    if (IW % 4 != 0) return 0;
    if (OC % 64 != 0) return 0;
    if (IC % 16 != 0) return 0;
    int IWs = padded_stride(IW, PW);
    if (IWs < OW + 8) return 0;                  // vector over-read slack
    if (OW % 8 == 0 && OC % 32 == 0) *cfg = 1;  // RM=8, RN=8, NG=4, KC=16, WARPS=4
    else                             *cfg = 0;  // RM=4, RN=16, NG=4, KC=16, WARPS=8
    return 1;
}

extern "C" void adder_forward_launch(int cfg, const __half* xp, const __half* wh, float* y,
                                     int B, int IC, int IHp, int IWs, int OC, int OH, int OW,
                                     cudaStream_t s) {
    if (cfg == 1) launch_forward<3, 3, 8, 8, 4, 16, 4>(xp, wh, y, B, IC, IHp, IWs, OC, OH, OW, s);
    else          launch_forward<3, 3, 4, 16, 4, 16, 8>(xp, wh, y, B, IC, IHp, IWs, OC, OH, OW, s);
}
