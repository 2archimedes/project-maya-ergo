// src/ergo/ergo_kernels.cu - maya-ergo's own kernels (ergo_kernels.cuh).  Block-wide reductions through shared memory
// only (no warp-size assumption: gfx906's wave64 and NVIDIA's warp32 alike).
#include "ergo_kernels.cuh"

#include <cuda_fp16.h>
#if !defined(STRATA_USE_HIP)
#include <cuda_bf16.h>
#endif
#include "../ds4/ds4_numerics.cuh"   // (BF16 on HIP: the same bits in plain arithmetic)

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace ergo::k {
namespace {

constexpr int kHd = 128;      // head dim (the kernels' only one)
constexpr int kTile = 256;    // attention: keys a tile

__device__ __forceinline__ uint16_t bf16_bits(float f) {
#if !defined(STRATA_USE_HIP)
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
#else
    return strata::ds4::bf16_rn(f);
#endif
}
__device__ __forceinline__ float bf16_val(uint16_t b) { return __uint_as_float((unsigned) b << 16); }

// the sum of v over a block of NT threads (every thread gets it); red: NT floats of shared memory
template <int NT>
__device__ __forceinline__ float block_sum(float v, float* red) {
    red[threadIdx.x] = v;
    __syncthreads();
#pragma unroll
    for (int o = NT / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
        __syncthreads();
    }
    const float r = red[0];
    __syncthreads();
    return r;
}
template <int NT>
__device__ __forceinline__ float block_max(float v, float* red) {
    red[threadIdx.x] = v;
    __syncthreads();
#pragma unroll
    for (int o = NT / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]);
        __syncthreads();
    }
    const float r = red[0];
    __syncthreads();
    return r;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "ergo kernel %s: %s\n", what, cudaGetErrorString(e));
}

// one block (128 threads, a value each) a (token, head): q heads first, then k heads
__global__ void __launch_bounds__(kHd) qk_kernel(float* q, const float* k, const float* v, const float* qn,
                                                 const float* kn, const int* pos, int Hq, int Hkv, int rope,
                                                 const float* inv, float eps, uint16_t* kc, uint16_t* vc) {
    __shared__ float red[kHd];
    __shared__ float row[kHd];
    const int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const bool isq = h < Hq;
    const int hh = isq ? h : h - Hq;
    float x = isq ? q[((size_t) t * Hq + hh) * kHd + d] : k[((size_t) t * Hkv + hh) * kHd + d];
    const float ss = block_sum<kHd>(x * x, red);
    x = x * rsqrtf(ss / kHd + eps) * (isq ? qn[d] : kn[d]);
    if (rope) {   // NORM: pairs (2i, 2i + 1)
        row[d] = x;
        __syncthreads();
        const int i = d >> 1;
        const float ang = (float) pos[t] * inv[i];
        float sn, cs;
        sincosf(ang, &sn, &cs);
        const float x0 = row[2 * i], x1 = row[2 * i + 1];
        x = (d & 1) ? x0 * sn + x1 * cs : x0 * cs - x1 * sn;
    }
    if (isq) {
        q[((size_t) t * Hq + hh) * kHd + d] = x;
    } else {
        const size_t at = ((size_t) pos[t] * Hkv + hh) * kHd + d;
        kc[at] = bf16_bits(x);
        vc[at] = bf16_bits(v[((size_t) t * Hkv + hh) * kHd + d]);
    }
}

// one block (128 threads) a (query head, token): tiles of kTile keys - each thread scores kTile / 128 keys (a whole
// 128-value dot each), the tile's softmax weights in shared memory, then each thread (a value d) adds its column
__global__ void __launch_bounds__(kHd) attn_kernel(const float* q, const uint16_t* kc, const uint16_t* vc,
                                                   const int* pos, int Hq, int Hkv, int window, float scale,
                                                   float* out) {
    __shared__ float qs[kHd];
    __shared__ float p[kTile];
    __shared__ float red[kHd];
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int kvh = h / (Hq / Hkv);
    qs[d] = q[((size_t) t * Hq + h) * kHd + d] * scale;
    __syncthreads();
    const int hi = pos[t];
    const int lo = window > 0 ? max(0, hi - window + 1) : 0;
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (int j0 = lo; j0 <= hi; j0 += kTile) {
        const int n = min(kTile, hi - j0 + 1);
        float tmax = -INFINITY;
        for (int jj = d; jj < n; jj += kHd) {
            const uint16_t* kr = kc + ((size_t) (j0 + jj) * Hkv + kvh) * kHd;
            float sdot = 0.0f;
#pragma unroll 8
            for (int c = 0; c < kHd; ++c) sdot += qs[c] * bf16_val(kr[c]);
            p[jj] = sdot;
            tmax = fmaxf(tmax, sdot);
        }
        tmax = block_max<kHd>(tmax, red);
        const float mn = fmaxf(m, tmax);
        const float corr = expf(m - mn);   // (m -inf at the first tile: 0)
        float ps = 0.0f;
        for (int jj = d; jj < n; jj += kHd) {
            const float e = expf(p[jj] - mn);
            p[jj] = e;
            ps += e;
        }
        ps = block_sum<kHd>(ps, red);   // (its syncs also publish p)
        l = l * corr + ps;
        acc *= corr;
        for (int jj = 0; jj < n; ++jj) acc += p[jj] * bf16_val(vc[((size_t) (j0 + jj) * Hkv + kvh) * kHd + d]);
        m = mn;
        __syncthreads();   // (p rewritten by the next tile)
    }
    out[((size_t) t * Hq + h) * kHd + d] = l > 0.0f ? acc / l : 0.0f;
}

__global__ void relu2_kernel(const float* x, size_t n, float* y, uint16_t* y16) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float r = fmaxf(x[i], 0.0f);
        const float v = r * r;
        if (y) y[i] = v;
        if (y16) y16[i] = __half_as_ushort(__float2half_rn(v));
    }
}

// one block (256 threads) a pick
__global__ void __launch_bounds__(256) expert_norm_kernel(float* y, const int* inv, const int* top, const float* pn,
                                                          int K, int D, float eps) {
    __shared__ float red[256];
    const int e = blockIdx.x;   // t * K + i
    float* r = y + (size_t) inv[e] * D;
    const float* w = pn + (size_t) top[e] * D;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) ss += r[c] * r[c];
    ss = block_sum<256>(ss, red);
    const float sc = rsqrtf(ss / D + eps);
    for (int c = threadIdx.x; c < D; c += 256) r[c] = r[c] * sc * w[c];
}

__global__ void __launch_bounds__(256) post_residual_kernel(const float* x, const float* w, const float* rs, int D,
                                                            float eps, float* h) {
    __shared__ float red[256];
    const float* xr = x + (size_t) blockIdx.x * D;
    float* hr = h + (size_t) blockIdx.x * D;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < D; c += 256) ss += xr[c] * xr[c];
    ss = block_sum<256>(ss, red);
    const float sc = rsqrtf(ss / D + eps);
    for (int c = threadIdx.x; c < D; c += 256) hr[c] = xr[c] * sc * w[c] + hr[c] * rs[c];
}

}  // namespace

void qk_norm_rope(float* q, const float* k, const float* v, const float* qn, const float* kn, const int* pos, int T,
                  int Hq, int Hkv, bool rope, const float* inv, float eps, uint16_t* kc, uint16_t* vc, cudaStream_t s) {
    if (T <= 0) return;
    qk_kernel<<<dim3((unsigned) (Hq + Hkv), (unsigned) T), kHd, 0, s>>>(q, k, v, qn, kn, pos, Hq, Hkv, rope ? 1 : 0,
                                                                         inv, eps, kc, vc);
    check("qk_norm_rope");
}

void attn(const float* q, const uint16_t* kc, const uint16_t* vc, const int* pos, int T, int Hq, int Hkv, int window,
          float scale, float* out, cudaStream_t s) {
    if (T <= 0) return;
    attn_kernel<<<dim3((unsigned) Hq, (unsigned) T), kHd, 0, s>>>(q, kc, vc, pos, Hq, Hkv, window, scale, out);
    check("attn");
}

void relu2(const float* x, size_t n, float* y, uint16_t* y16, cudaStream_t s) {
    if (n == 0) return;
    const unsigned blocks = (unsigned) std::min<size_t>((n + 255) / 256, 65535);
    relu2_kernel<<<blocks, 256, 0, s>>>(x, n, y, y16);
    check("relu2");
}

void expert_norm(float* y, const int* inv, const int* top, const float* pn, int T, int K, int D, float eps,
                 cudaStream_t s) {
    if (T <= 0) return;
    expert_norm_kernel<<<(unsigned) (T * K), 256, 0, s>>>(y, inv, top, pn, K, D, eps);
    check("expert_norm");
}

void post_residual(const float* x, const float* w, const float* rs, int T, int D, float eps, float* h, cudaStream_t s) {
    if (T <= 0) return;
    post_residual_kernel<<<(unsigned) T, 256, 0, s>>>(x, w, rs, D, eps, h);
    check("post_residual");
}

}  // namespace ergo::k
