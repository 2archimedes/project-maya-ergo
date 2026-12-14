// src/ergo/ergo_gv.cu - maya-ergo's dense Q8_0 GEMVs for gfx906 (ergo_gv.cuh).
#include "ergo_gv.cuh"

#include <cuda_fp16.h>

#include <cmath>

namespace ergo::gv {
namespace {

constexpr int kWave = 64;           // gfx906's wavefront
constexpr int kWaves = 4;           // a block's
constexpr int kThreads = kWave * kWaves;

// one row a block: the row's bytes to shared memory, then {q[k], d[k / 32]} back in place
__global__ void __launch_bounds__(256) repack_kernel(uint8_t* w, int k) {
    extern __shared__ uint32_t sm[];
    const int nb = k / 32;
    const size_t rb = (size_t) nb * 34;
    uint8_t* row = w + (size_t) blockIdx.x * rb;
    const uint32_t* src = (const uint32_t*) row;
    for (int i = threadIdx.x; i < (int) (rb / 4); i += blockDim.x) sm[i] = src[i];
    __syncthreads();
    const uint8_t* b = (const uint8_t*) sm;
    for (int i = threadIdx.x; i < k; i += blockDim.x) row[i] = b[(size_t) (i >> 5) * 34 + 2 + (i & 31)];
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
        row[k + 2 * i] = b[(size_t) i * 34];
        row[k + 2 * i + 1] = b[(size_t) i * 34 + 1];
    }
}

// one 32-value block a thread
__global__ void act_kernel(const float* x, size_t ldx, int k, int8_t* xq, float* xd) {
    const int nb = k / 32;
    const int b = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
    if (b >= nb) return;
    const float* p = x + (size_t) c * ldx + (size_t) b * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(p[i]));
    const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
    int8_t* q = xq + (size_t) c * k + (size_t) b * 32;
    for (int i = 0; i < 32; ++i) q[i] = (int8_t) __float2int_rn(p[i] * id);
    xd[(size_t) c * nb + b] = d;
}

__device__ __forceinline__ int dot16(const int4 a, const int4 b) {
    int s = __builtin_amdgcn_sdot4(a.x, b.x, 0, false);
    s = __builtin_amdgcn_sdot4(a.y, b.y, s, false);
    s = __builtin_amdgcn_sdot4(a.z, b.z, s, false);
    return __builtin_amdgcn_sdot4(a.w, b.w, s, false);
}

// a wave a row: lane l reads 16 values at l * 16 + 1024 i (the 64 lanes: 1024 values, 32 blocks, a step)
template <int NC>
__global__ void __launch_bounds__(kThreads) gemv_kernel(const uint8_t* __restrict__ w, int n, int k,
                                                        const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                        int ncol, float* __restrict__ y, size_t ldy) {
    const int lane = threadIdx.x & (kWave - 1), wv = threadIdx.x / kWave;
    const int r = blockIdx.x * kWaves + wv;
    if (r >= n) return;
    const int nb = k / 32;
    const uint8_t* row = w + (size_t) r * ((size_t) k + (size_t) nb * 2);
    const int8_t* q = (const int8_t*) row;
    const __half* dw = (const __half*) (row + k);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll 4
    for (int off = lane * 16; off < k; off += kWave * 16) {
        const int4 wq = *(const int4*) (q + off);
        const int b = off >> 5;
        const float d = __half2float(dw[b]);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < ncol) {
                const int4 xv = *(const int4*) (xq + (size_t) c * k + off);
                acc[c] = fmaf((float) dot16(wq, xv), d * xd[(size_t) c * nb + b], acc[c]);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c];
#pragma unroll
        for (int o = kWave / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, kWave);
        if (lane == 0 && c < ncol) y[(size_t) c * ldy + r] = v;
    }
}

template <int NC>
void launch(const uint8_t* w, int n, int k, const int8_t* xq, const float* xd, int ncol, float* y, size_t ldy,
            cudaStream_t s) {
    gemv_kernel<NC><<<(n + kWaves - 1) / kWaves, kThreads, 0, s>>>(w, n, k, xq, xd, ncol, y, ldy);
}

}  // namespace

bool q8_repack(uint8_t* w, int n, int k, cudaStream_t s) {
    if (k % 256 != 0 || (size_t) k / 32 * 34 > 64 * 1024 || ((uintptr_t) w & 15) != 0) return false;
    repack_kernel<<<n, 256, (size_t) k / 32 * 34, s>>>(w, k);
    return cudaGetLastError() == cudaSuccess;
}

void q8_act(const float* x, size_t ldx, int ncol, int k, int8_t* xq, float* xd, cudaStream_t s) {
    const int nb = k / 32;
    act_kernel<<<dim3((unsigned) ((nb + 127) / 128), (unsigned) ncol), 128, 0, s>>>(x, ldx, k, xq, xd);
}

bool gemv(const uint8_t* w, int n, int k, const int8_t* xq, const float* xd, int ncol, float* y, size_t ldy,
          cudaStream_t s) {
    if (ncol < 1 || ncol > kMaxCols || k % 256 != 0) return false;
    if (ncol == 1) launch<1>(w, n, k, xq, xd, ncol, y, ldy, s);
    else if (ncol <= 2) launch<2>(w, n, k, xq, xd, ncol, y, ldy, s);
    else if (ncol <= 4) launch<4>(w, n, k, xq, xd, ncol, y, ldy, s);
    else if (ncol <= 8) launch<8>(w, n, k, xq, xd, ncol, y, ldy, s);
    else launch<16>(w, n, k, xq, xd, ncol, y, ldy, s);
    return true;
}

}  // namespace ergo::gv
