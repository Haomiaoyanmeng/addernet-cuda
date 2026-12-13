// AdderNet backward: gradient with respect to the input.
//
//   grad_in[n][ic][ih][iw] = sum_{oc,kh,kw} hardtanh(W[oc][ic][kh][kw] - X[n][ic][ih][iw])
//                                                * G[n][oc][ih+PH-kh][iw+PW-kw]
//
// G is first transposed into fp16 NHWC with the spatial padding folded in (gp), so the
// inner loop needs no bounds checks.  Per element pair the math is
//     HADD2 (w - x), HMNMX2 clamp x2, HFMA2 (grad += clamp * g)
//
// The reduction runs over output channels: each thread owns RN of them and the OCG
// threads sharing the same pixel group (contiguous lanes of one warp) are reduced with
// __shfl_down_sync.  The ic-amortized variant (gi2) keeps one block on ICB input-channel
// planes with the same pixel tile, so the ic-independent g loads are reused ICB times.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#define DEV_INLINE __device__ __forceinline__

// g fp32 NCHW [B][OC][OH][OW] -> gp half [B][GH][GWS][OC]
//   gp[n][r][c1][oc] = G[n][oc][r - offR][c1 - 1 - offC]  (zeros outside)
__global__ void gtrans_kernel(const float* __restrict__ g, __half* __restrict__ gp,
                              int OC, int OH, int OW, int GH, int GWS,
                              int offR, int offC) {
    int n = blockIdx.z;
    long per = (long)GH * GWS * OC;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < per;
         idx += (long)gridDim.x * blockDim.x) {
        int oc = idx % OC;
        int c1 = (idx / OC) % GWS;
        int r  = idx / ((long)OC * GWS);
        int oh = r - offR;
        int ow = c1 - 1 - offC;
        __half v = __float2half_rn(0.f);
        if (oh >= 0 && oh < OH && ow >= 0 && ow < OW)
            v = __float2half_rn(__ldg(g + ((long)n * OC + oc) * OH * OW + (long)oh * OW + ow));
        gp[((long)n * GH + r) * GWS * OC + (long)c1 * OC + oc] = v;
    }
}

// ---------------------------------------------------------------------------
// grad_in, one (n,ic) plane per block (fallback when IC % ICB != 0)
// ---------------------------------------------------------------------------
template <int RM, int RN, int OCG, int WARPS>
__global__ void __launch_bounds__(32 * WARPS)
gi_kernel(const __half* __restrict__ xp, const __half* __restrict__ wh,
          const __half* __restrict__ gp, float* __restrict__ gi,
          int IC, int IHp, int IWs, int OC, int IH, int IW, int GH, int GWS) {
    constexpr int THREADS = 32 * WARPS;
    constexpr int PIX_GROUPS = THREADS / OCG;
    constexpr int P = PIX_GROUPS * RM;
    constexpr int OP = RN / 2;
    constexpr int NG = RM + 2;

    const int tid  = threadIdx.x;
    const int og   = tid % OCG;
    const int pgt  = tid / OCG;

    const int plane = blockIdx.y;
    const int n = plane / IC, ic = plane % IC;

    const int p0 = (int)blockIdx.x * P + pgt * RM;
    if (p0 + RM > IH * IW) return;
    const int oh = p0 / IW;
    const int ow0 = p0 % IW;
    const int oc0 = og * RN;

    const __half* xb  = xp + ((long)n * IC + ic) * IHp * IWs;
    const __half* whb = wh + (long)ic * 9 * OC;
    const __half* gpb = gp + (long)n * GH * GWS * OC;

    __half2 xb2[RM];
#pragma unroll
    for (int p = 0; p < RM; p++)
        xb2[p] = __half2half2(xb[(long)(oh + 1) * IWs + ow0 + 1 + p]);

    __half2 acc[RM][OP];
#pragma unroll
    for (int p = 0; p < RM; p++)
#pragma unroll
        for (int j = 0; j < OP; j++) acc[p][j] = __float2half2_rn(0.f);

#pragma unroll
    for (int kh = 0; kh < 3; kh++) {
        __half2 gpk[NG][OP];
        const __half* gq0 = gpb + ((long)(oh + 2 - kh) * GWS + (ow0 + 1)) * OC + oc0;
#pragma unroll
        for (int t = 0; t < NG; t++) {
#pragma unroll
            for (int j0 = 0; j0 < OP; j0 += 4) {
                uint4 gv = *reinterpret_cast<const uint4*>(gq0 + (long)t * OC + 2 * j0);
                gpk[t][j0 + 0] = reinterpret_cast<__half2*>(&gv)[0];
                gpk[t][j0 + 1] = reinterpret_cast<__half2*>(&gv)[1];
                gpk[t][j0 + 2] = reinterpret_cast<__half2*>(&gv)[2];
                gpk[t][j0 + 3] = reinterpret_cast<__half2*>(&gv)[3];
            }
        }
#pragma unroll
        for (int kw = 0; kw < 3; kw++) {
            const __half* wp = whb + (long)(kh * 3 + kw) * OC + oc0;
#pragma unroll
            for (int j0 = 0; j0 < OP; j0 += 4) {
                uint4 wv = *reinterpret_cast<const uint4*>(wp + 2 * j0);
                __half2 wj[4];
                wj[0] = reinterpret_cast<__half2*>(&wv)[0];
                wj[1] = reinterpret_cast<__half2*>(&wv)[1];
                wj[2] = reinterpret_cast<__half2*>(&wv)[2];
                wj[3] = reinterpret_cast<__half2*>(&wv)[3];
#pragma unroll
                for (int p = 0; p < RM; p++) {
                    const int gidx = p + 2 - kw;
#pragma unroll
                    for (int jj = 0; jj < 4; jj++) {
                        if (j0 + jj >= OP) break;
                        __half2 d = __hsub2(wj[jj], xb2[p]);
                        __half2 c = __hmax2(__hmin2(d, __float2half2_rn(1.f)),
                                            __float2half2_rn(-1.f));
                        acc[p][j0 + jj] = __hfma2(c, gpk[gidx][j0 + jj], acc[p][j0 + jj]);
                    }
                }
            }
        }
    }

    float vals[RM];
#pragma unroll
    for (int p = 0; p < RM; p++) {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < OP; j++) {
            float2 d = __half22float2(acc[p][j]);
            v += d.x + d.y;
        }
        vals[p] = v;
    }
#pragma unroll
    for (int p = 0; p < RM; p++) {
        float v = vals[p];
#pragma unroll
        for (int off = OCG / 2; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off, OCG);
        vals[p] = v;
    }
    if (og == 0) {
        float* gip = gi + ((long)n * IC + ic) * IH * IW + (long)oh * IW + ow0;
#pragma unroll
        for (int p = 0; p < RM; p += 4) {
            *reinterpret_cast<float4*>(gip + p) =
                make_float4(vals[p + 0], vals[p + 1], vals[p + 2], vals[p + 3]);
        }
    }
}

// ---------------------------------------------------------------------------
// grad_in, ICB input-channel planes per block (main path)
// ---------------------------------------------------------------------------
template <int RM, int RN, int OCG, int ICB, int WARPS>
__global__ void __launch_bounds__(32 * WARPS)
gi2_kernel(const __half* __restrict__ xp, const __half* __restrict__ wh,
           const __half* __restrict__ gp, float* __restrict__ gi,
           int IC, int IHp, int IWs, int OC, int IH, int IW, int GH, int GWS) {
    constexpr int THREADS = 32 * WARPS;
    constexpr int PIX_GROUPS = THREADS / OCG;
    constexpr int P = PIX_GROUPS * RM;
    constexpr int OP = RN / 2;
    constexpr int NG = RM + 2;

    const int tid = threadIdx.x;
    const int og = tid % OCG;
    const int pgt = tid / OCG;

    const int groups = IC / ICB;
    const int n = blockIdx.y / groups;
    const int ic0 = (blockIdx.y % groups) * ICB;

    const int p0 = (int)blockIdx.x * P + pgt * RM;
    if (p0 + RM > IH * IW) return;
    const int oh = p0 / IW;
    const int ow0 = p0 % IW;
    const int oc0 = og * RN;

    const __half* whb = wh + (long)ic0 * 9 * OC;
    const __half* gpb = gp + (long)n * GH * GWS * OC;

    __half2 xb2[ICB][RM];
#pragma unroll
    for (int ii = 0; ii < ICB; ii++)
#pragma unroll
        for (int p = 0; p < RM; p++)
            xb2[ii][p] = __half2half2(
                xp[((long)n * IC + ic0 + ii) * IHp * IWs + (long)(oh + 1) * IWs + ow0 + 1 + p]);

    __half2 acc[ICB][RM][OP];
#pragma unroll
    for (int ii = 0; ii < ICB; ii++)
#pragma unroll
        for (int p = 0; p < RM; p++)
#pragma unroll
            for (int j = 0; j < OP; j++) acc[ii][p][j] = __float2half2_rn(0.f);

#pragma unroll
    for (int kh = 0; kh < 3; kh++) {
        __half2 gpk[NG][OP];
        const __half* gq0 = gpb + ((long)(oh + 2 - kh) * GWS + (ow0 + 1)) * OC + oc0;
#pragma unroll
        for (int t = 0; t < NG; t++)
#pragma unroll
            for (int j0 = 0; j0 < OP; j0 += 4) {
                uint4 gv = *reinterpret_cast<const uint4*>(gq0 + (long)t * OC + 2 * j0);
                gpk[t][j0 + 0] = reinterpret_cast<__half2*>(&gv)[0];
                gpk[t][j0 + 1] = reinterpret_cast<__half2*>(&gv)[1];
                gpk[t][j0 + 2] = reinterpret_cast<__half2*>(&gv)[2];
                gpk[t][j0 + 3] = reinterpret_cast<__half2*>(&gv)[3];
            }
#pragma unroll
        for (int kw = 0; kw < 3; kw++) {
            const __half* wp = whb + (long)(kh * 3 + kw) * OC + oc0;
#pragma unroll
            for (int j0 = 0; j0 < OP; j0 += 4) {
                __half2 wj[4];
#pragma unroll
                for (int ii = 0; ii < ICB; ii++) {
                    const __half* wpi = wp + (long)ii * 9 * OC;
                    uint4 wv = *reinterpret_cast<const uint4*>(wpi + 2 * j0);
                    __half2 wq[4] = {reinterpret_cast<__half2*>(&wv)[0],
                                     reinterpret_cast<__half2*>(&wv)[1],
                                     reinterpret_cast<__half2*>(&wv)[2],
                                     reinterpret_cast<__half2*>(&wv)[3]};
#pragma unroll
                    for (int jj = 0; jj < 4; jj++) {
                        if (j0 + jj >= OP) break;
#pragma unroll
                        for (int p = 0; p < RM; p++) {
                            __half2 d2 = __hsub2(wq[jj], xb2[ii][p]);
                            __half2 c2 = __hmax2(__hmin2(d2, __float2half2_rn(1.f)),
                                                 __float2half2_rn(-1.f));
                            acc[ii][p][j0 + jj] = __hfma2(c2, gpk[p + 2 - kw][j0 + jj],
                                                          acc[ii][p][j0 + jj]);
                        }
                    }
                }
                (void)wj;
            }
        }
    }

#pragma unroll
    for (int ii = 0; ii < ICB; ii++) {
        float vals[RM];
#pragma unroll
        for (int p = 0; p < RM; p++) {
            float v = 0.f;
#pragma unroll
            for (int j = 0; j < OP; j++) {
                float2 d = __half22float2(acc[ii][p][j]);
                v += d.x + d.y;
            }
            vals[p] = v;
        }
#pragma unroll
        for (int p = 0; p < RM; p++) {
            float v = vals[p];
#pragma unroll
            for (int off = OCG / 2; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, off, OCG);
            vals[p] = v;
        }
        if (og == 0) {
            float* gip = gi + ((long)n * IC + ic0 + ii) * IH * IW + (long)oh * IW + ow0;
#pragma unroll
            for (int p = 0; p < RM; p += 4)
                *reinterpret_cast<float4*>(gip + p) =
                    make_float4(vals[p + 0], vals[p + 1], vals[p + 2], vals[p + 3]);
        }
    }
}

// ---------------------------------------------------------------------------
// generic fallback (any shape / stride)
// ---------------------------------------------------------------------------
__global__ void gi_generic_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                  const float* __restrict__ g, float* __restrict__ gi,
                                  int B, int IC, int IH, int IW, int OC, int OH, int OW,
                                  int KH, int KW, int SH, int SW, int PH, int PW) {
    long total = (long)B * IC * IH * IW;
    for (long idx = blockIdx.x * (long)blockDim.x + threadIdx.x; idx < total;
         idx += (long)gridDim.x * blockDim.x) {
        int iw = idx % IW, ih = (idx / IW) % IH;
        int ic = (idx / ((long)IW * IH)) % IC;
        int n  = idx / ((long)IW * IH * IC);
        float acc = 0.f;
        for (int kh = 0; kh < KH; kh++) {
            if ((ih + PH - kh) % SH) continue;
            int oh = (ih + PH - kh) / SH;
            if (oh < 0 || oh >= OH) continue;
            for (int kw = 0; kw < KW; kw++) {
                if ((iw + PW - kw) % SW) continue;
                int ow = (iw + PW - kw) / SW;
                if (ow < 0 || ow >= OW) continue;
                for (int oc = 0; oc < OC; oc++) {
                    float d = w[(oc * IC + ic) * KH * KW + kh * KW + kw] - x[idx];
                    d = fminf(fmaxf(d, -1.f), 1.f);
                    acc += d * g[((long)n * OC + oc) * OH * OW + (long)oh * OW + ow];
                }
            }
        }
        gi[idx] = acc;
    }
}

// ---------------------------------------------------------------------------
// host-side launchers
// ---------------------------------------------------------------------------
extern "C" void gtrans_launch(const float* g, __half* gp, int B, int OC, int OH, int OW,
                              int GH, int GWS, int offR, int offC, cudaStream_t s) {
    long per = (long)GH * GWS * OC;
    dim3 grid((unsigned)((per + 255) / 256 > 65535 ? 65535 : (per + 255) / 256), 1, B);
    gtrans_kernel<<<grid, 256, 0, s>>>(g, gp, OC, OH, OW, GH, GWS, offR, offC);
}

extern "C" void gi_generic_launch(const float* x, const float* w, const float* g, float* gi,
                                  int B, int IC, int IH, int IW, int OC, int OH, int OW,
                                  int KH, int KW, int SH, int SW, int PH, int PW,
                                  cudaStream_t s) {
    long total = (long)B * IC * IH * IW;
    int blocks = (int)min((long)65535, (total + 255) / 256);
    gi_generic_kernel<<<blocks, 256, 0, s>>>(x, w, g, gi, B, IC, IH, IW, OC, OH, OW,
                                             KH, KW, SH, SW, PH, PW);
}

extern "C" int gi_plan(int IC, int OC, int IW, int SH, int SW, int PH, int PW) {
    if (SH != 1 || SW != 1) return 0;
    if (PH != 1 || PW != 1) return 0;
    if (IW % 4 != 0) return 0;
    if (OC != 64 && OC != 128 && OC != 256) return 0;
    if (IC % 8 == 0) return 2;        // ic-amortized variant
    return 1;                          // one plane per block
}

template <int RM, int RN, int OCG, int ICB, int WARPS>
static void gi2_impl(const __half* xp, const __half* wh, const __half* gp, float* gi,
                     int B, int IC, int IHp, int IWs, int OC, int IH, int IW,
                     int GH, int GWS, cudaStream_t s) {
    constexpr int THREADS = 32 * WARPS;
    constexpr int P = (THREADS / OCG) * RM;
    dim3 grid((IH * IW + P - 1) / P, B * (IC / ICB));
    gi2_kernel<RM, RN, OCG, ICB, WARPS><<<grid, THREADS, 0, s>>>(xp, wh, gp, gi,
                                                                 IC, IHp, IWs, OC, IH, IW, GH, GWS);
}

template <int RM, int RN, int OCG, int WARPS>
static void gi_impl(const __half* xp, const __half* wh, const __half* gp, float* gi,
                    int B, int IC, int IHp, int IWs, int OC, int IH, int IW,
                    int GH, int GWS, cudaStream_t s) {
    constexpr int THREADS = 32 * WARPS;
    constexpr int P = (THREADS / OCG) * RM;
    dim3 grid((IH * IW + P - 1) / P, B * IC);
    gi_kernel<RM, RN, OCG, WARPS><<<grid, THREADS, 0, s>>>(xp, wh, gp, gi,
                                                           IC, IHp, IWs, OC, IH, IW, GH, GWS);
}

extern "C" void gi_fast_launch(int plan, const __half* xp, const __half* wh, const __half* gp,
                               float* gi, int B, int IC, int IHp, int IWs, int OC,
                               int IH, int IW, int GH, int GWS, cudaStream_t s) {
    if (plan == 2) {
        switch (OC) {
            case 64:  gi2_impl<4, 8, 8, 8, 8>(xp, wh, gp, gi, B, IC, IHp, IWs, OC, IH, IW, GH, GWS, s); break;
            case 128: gi2_impl<4, 8, 16, 8, 8>(xp, wh, gp, gi, B, IC, IHp, IWs, OC, IH, IW, GH, GWS, s); break;
            default:  gi2_impl<4, 8, 32, 8, 8>(xp, wh, gp, gi, B, IC, IHp, IWs, OC, IH, IW, GH, GWS, s); break;
        }
    } else {
        switch (OC) {
            case 64:  gi_impl<4, 8, 8, 8>(xp, wh, gp, gi, B, IC, IHp, IWs, OC, IH, IW, GH, GWS, s); break;
            case 128: gi_impl<4, 8, 16, 8>(xp, wh, gp, gi, B, IC, IHp, IWs, OC, IH, IW, GH, GWS, s); break;
            default:  gi_impl<4, 8, 32, 8>(xp, wh, gp, gi, B, IC, IHp, IWs, OC, IH, IW, GH, GWS, s); break;
        }
    }
}
