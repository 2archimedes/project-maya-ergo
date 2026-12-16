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

// a thread a value, the 32 lanes of a block their amax by shuffles (the same d and q as act_kernel)
__global__ void act2_kernel(const float* x, size_t ldx, int k, int8_t* xq, float* xd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
    if (i >= k) return;
    const float v = x[(size_t) c * ldx + i];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, 32));
    const float d = a / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
    xq[(size_t) c * k + i] = (int8_t) __float2int_rn(v * id);
    if ((i & 31) == 0) xd[(size_t) c * (k / 32) + (i >> 5)] = d;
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
template <int NC, bool NT = false, int UN = 4>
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
#pragma unroll UN
    for (int off = lane * 16; off < k; off += kWave * 16) {
        int4 wq;
        if constexpr (NT) {
            typedef int v4 __attribute__((ext_vector_type(4)));
            const v4 v = __builtin_nontemporal_load((const v4*) (q + off));
            wq = make_int4(v.x, v.y, v.z, v.w);
        } else {
            wq = *(const int4*) (q + off);
        }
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

typedef int v4i __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int dot16v(const v4i a, const v4i b) {
    int s = __builtin_amdgcn_sdot4(a.x, b.x, 0, false);
    s = __builtin_amdgcn_sdot4(a.y, b.y, s, false);
    s = __builtin_amdgcn_sdot4(a.z, b.z, s, false);
    return __builtin_amdgcn_sdot4(a.w, b.w, s, false);
}

// v2: a wave R rows; per chunk of 8 steps (8192 values) every weight word and scale of the R rows loaded first (all
// the wave's loads in flight at once), then the activations and the dots.  NT: nontemporal weight loads.
template <int NC, int R, int WV, bool NT>
__global__ void __launch_bounds__(WV * 64) gemv2_kernel(const uint8_t* __restrict__ w, int n, int k,
                                                        const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                        int ncol, float* __restrict__ y, size_t ldy) {
    const int lane = threadIdx.x & 63, wv = threadIdx.x >> 6;
    const int r0 = (blockIdx.x * WV + wv) * R;
    if (r0 >= n) return;
    const int nb = k / 32;
    const size_t rb = (size_t) k + (size_t) nb * 2;
    float acc[R][NC];
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[rr][c] = 0.0f;
    for (int base = 0; base < k; base += 8 * 1024) {
        v4i wq[R][8];
        float ds[R][8];
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            const int off = base + st * 1024 + lane * 16;
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const bool ok = off < k && r0 + rr < n;
                const uint8_t* row = w + (size_t) (ok ? r0 + rr : r0) * rb;
                const int o = ok ? off : 0;
                v4i v;
                if constexpr (NT) v = __builtin_nontemporal_load((const v4i*) (row + o));
                else v = *(const v4i*) (row + o);
                const uint16_t hb = *(const uint16_t*) (row + k + 2 * (o >> 5));
                wq[rr][st] = ok ? v : v4i{0, 0, 0, 0};
                ds[rr][st] = ok ? __half2float(__ushort_as_half(hb)) : 0.0f;
            }
        }
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            const int off = base + st * 1024 + lane * 16;
            if (off < k) {
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (c < ncol) {
                        const v4i xv = *(const v4i*) (xq + (size_t) c * k + off);
                        const float xs = xd[(size_t) c * nb + (off >> 5)];
#pragma unroll
                        for (int rr = 0; rr < R; ++rr)
                            acc[rr][c] = fmaf((float) dot16v(wq[rr][st], xv), ds[rr][st] * xs, acc[rr][c]);
                    }
            }
        }
    }
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = acc[rr][c];
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
            if (lane == 0 && c < ncol && r0 + rr < n) y[(size_t) c * ldy + r0 + rr] = v;
        }
}

// v3: a wave R rows stepping together (v1's lanes and order a row): a step's R weight words, then each column's
// activation word once for the R rows
template <int NC, int R, int WV>
__global__ void __launch_bounds__(WV * 64) gemv3_kernel(const uint8_t* __restrict__ w, int n, int k,
                                                        const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                        int ncol, float* __restrict__ y, size_t ldy) {
    const int lane = threadIdx.x & 63, wv = threadIdx.x >> 6;
    const int r0 = (blockIdx.x * WV + wv) * R;
    if (r0 >= n) return;
    const int nb = k / 32;
    const size_t rb = (size_t) k + (size_t) nb * 2;
    const uint8_t* rows[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) rows[rr] = w + (size_t) min(r0 + rr, n - 1) * rb;
    float acc[R][NC];
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[rr][c] = 0.0f;
#pragma unroll 2
    for (int off = lane * 16; off < k; off += 1024) {
        const int b = off >> 5;
        v4i wq[R];
        float d[R];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            wq[rr] = *(const v4i*) (rows[rr] + off);
            d[rr] = __half2float(__ushort_as_half(*(const uint16_t*) (rows[rr] + k + 2 * b)));
        }
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < ncol) {
                const v4i xv = *(const v4i*) (xq + (size_t) c * k + off);
                const float xs = xd[(size_t) c * nb + b];
#pragma unroll
                for (int rr = 0; rr < R; ++rr)
                    acc[rr][c] = fmaf((float) dot16v(wq[rr], xv), d[rr] * xs, acc[rr][c]);
            }
    }
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = acc[rr][c];
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
            if (lane == 0 && c < ncol && r0 + rr < n) y[(size_t) c * ldy + r0 + rr] = v;
        }
}

template <int R, int WV>
void launch3c(const uint8_t* w, int n, int k, const int8_t* xq, const float* xd, int ncol, float* y, size_t ldy,
              cudaStream_t s) {
    const unsigned g = (unsigned) ((n + WV * R - 1) / (WV * R));
    if (ncol == 1) gemv3_kernel<1, R, WV><<<g, WV * 64, 0, s>>>(w, n, k, xq, xd, ncol, y, ldy);
    else if (ncol <= 2) gemv3_kernel<2, R, WV><<<g, WV * 64, 0, s>>>(w, n, k, xq, xd, ncol, y, ldy);
    else if (ncol <= 4) gemv3_kernel<4, R, WV><<<g, WV * 64, 0, s>>>(w, n, k, xq, xd, ncol, y, ldy);
    else if (ncol <= 8) gemv3_kernel<8, R, WV><<<g, WV * 64, 0, s>>>(w, n, k, xq, xd, ncol, y, ldy);
    else gemv3_kernel<16, R, WV><<<g, WV * 64, 0, s>>>(w, n, k, xq, xd, ncol, y, ldy);
}

// The GGUF's Q8_0 rows as they are ({fp16 d, int8 q[32]} 34 bytes a block): a lane a block (the wave 64 adjacent
// blocks - 2176 bytes, coalesced), R rows a wave stepping together.  MODE 0: the block's bytes by unaligned 16-byte
// loads; 1: the 9 aligned words covering it, re-aligned by alignbyte (a block starts 0 or 2 modulo 4; a row's last
// block is odd - nb a multiple of 8 - so the words never pass the row's end).
template <int NC, int R, int MODE>
__global__ void __launch_bounds__(256) gemv_raw_kernel(const uint8_t* __restrict__ w, int n, int k,
                                                       const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                       int ncol, float* __restrict__ y, size_t ldy, size_t rb) {
    const int lane = threadIdx.x & 63, wv = threadIdx.x >> 6;
    const int r0 = (blockIdx.x * 4 + wv) * R;
    if (r0 >= n) return;
    const int nb = k / 32;
    float acc[R][NC];
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[rr][c] = 0.0f;
#pragma unroll 2
    for (int b = lane; b < nb; b += 64) {
        v4i q0[R], q1[R];
        float d[R];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            const uint8_t* p = w + (size_t) min(r0 + rr, n - 1) * rb + (size_t) b * 34;
            uint32_t hb;
            if constexpr (MODE == 0) {
                uint16_t h16;
                __builtin_memcpy(&h16, p, 2);
                __builtin_memcpy(&q0[rr], p + 2, 16);
                __builtin_memcpy(&q1[rr], p + 18, 16);
                hb = h16;
            } else {
                const uint32_t* a4 = (const uint32_t*) ((uintptr_t) p & ~(uintptr_t) 3);
                uint32_t u[9];
#pragma unroll
                for (int i = 0; i < 9; ++i) u[i] = a4[i];
                const bool odd = ((uintptr_t) p & 2) != 0;
                uint32_t qq[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) qq[i] = odd ? u[i + 1] : __builtin_amdgcn_alignbyte(u[i + 1], u[i], 2);
                hb = odd ? (u[0] >> 16) : (u[0] & 0xffffu);
                q0[rr] = v4i{(int) qq[0], (int) qq[1], (int) qq[2], (int) qq[3]};
                q1[rr] = v4i{(int) qq[4], (int) qq[5], (int) qq[6], (int) qq[7]};
            }
            d[rr] = __half2float(__ushort_as_half((unsigned short) hb));
        }
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < ncol) {
                const int8_t* xp = xq + (size_t) c * k + (size_t) b * 32;
                const v4i x0 = *(const v4i*) xp, x1 = *(const v4i*) (xp + 16);
                const float xs = xd[(size_t) c * nb + b];
#pragma unroll
                for (int rr = 0; rr < R; ++rr)
                    acc[rr][c] = fmaf((float) (dot16v(q0[rr], x0) + dot16v(q1[rr], x1)), d[rr] * xs, acc[rr][c]);
            }
    }
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = acc[rr][c];
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
            if (lane == 0 && c < ncol && r0 + rr < n) y[(size_t) c * ldy + r0 + rr] = v;
        }
}

template <int R, int MODE>
void launch_raw(const uint8_t* w, int n, int k, const int8_t* xq, const float* xd, int ncol, float* y, size_t ldy,
                cudaStream_t s, size_t rb = 0) {
    if (rb == 0) rb = (size_t) k / 32 * 34;
    const unsigned g = (unsigned) ((n + 4 * R - 1) / (4 * R));
    if (ncol == 1) gemv_raw_kernel<1, R, MODE><<<g, 256, 0, s>>>(w, n, k, xq, xd, ncol, y, ldy, rb);
    else if (ncol <= 2) gemv_raw_kernel<2, R, MODE><<<g, 256, 0, s>>>(w, n, k, xq, xd, ncol, y, ldy, rb);
    else if (ncol <= 4) gemv_raw_kernel<4, R, MODE><<<g, 256, 0, s>>>(w, n, k, xq, xd, ncol, y, ldy, rb);
    else if (ncol <= 8) gemv_raw_kernel<8, R, MODE><<<g, 256, 0, s>>>(w, n, k, xq, xd, ncol, y, ldy, rb);
    else gemv_raw_kernel<16, R, MODE><<<g, 256, 0, s>>>(w, n, k, xq, xd, ncol, y, ldy, rb);
}

template <int NC, int R, int WV, bool NT>
void launch2(const uint8_t* w, int n, int k, const int8_t* xq, const float* xd, int ncol, float* y, size_t ldy,
             cudaStream_t s) {
    const int per = WV * R;
    gemv2_kernel<NC, R, WV, NT><<<(n + per - 1) / per, WV * 64, 0, s>>>(w, n, k, xq, xd, ncol, y, ldy);
}

template <int R, int WV, bool NT>
void launch2c(const uint8_t* w, int n, int k, const int8_t* xq, const float* xd, int ncol, float* y, size_t ldy,
              cudaStream_t s) {
    if (ncol == 1) launch2<1, R, WV, NT>(w, n, k, xq, xd, ncol, y, ldy, s);
    else if (ncol <= 2) launch2<2, R, WV, NT>(w, n, k, xq, xd, ncol, y, ldy, s);
    else if (ncol <= 4) launch2<4, R, WV, NT>(w, n, k, xq, xd, ncol, y, ldy, s);
    else if (ncol <= 8) launch2<8, R, WV, NT>(w, n, k, xq, xd, ncol, y, ldy, s);
    else launch2<16, R, WV, NT>(w, n, k, xq, xd, ncol, y, ldy, s);
}

template <int NC, bool NT = false, int UN = 4>
void launch(const uint8_t* w, int n, int k, const int8_t* xq, const float* xd, int ncol, float* y, size_t ldy,
            cudaStream_t s) {
    gemv_kernel<NC, NT, UN><<<(n + kWaves - 1) / kWaves, kThreads, 0, s>>>(w, n, k, xq, xd, ncol, y, ldy);
}

template <bool NT, int UN>
void launch1c(const uint8_t* w, int n, int k, const int8_t* xq, const float* xd, int ncol, float* y, size_t ldy,
              cudaStream_t s) {
    if (ncol == 1) launch<1, NT, UN>(w, n, k, xq, xd, ncol, y, ldy, s);
    else if (ncol <= 2) launch<2, NT, UN>(w, n, k, xq, xd, ncol, y, ldy, s);
    else if (ncol <= 4) launch<4, NT, UN>(w, n, k, xq, xd, ncol, y, ldy, s);
    else if (ncol <= 8) launch<8, NT, UN>(w, n, k, xq, xd, ncol, y, ldy, s);
    else launch<16, NT, UN>(w, n, k, xq, xd, ncol, y, ldy, s);
}

}  // namespace

bool q8_repack(uint8_t* w, int n, int k, cudaStream_t s) {
    if (k % 256 != 0 || (size_t) k / 32 * 34 > 64 * 1024 || ((uintptr_t) w & 15) != 0) return false;
    repack_kernel<<<n, 256, (size_t) k / 32 * 34, s>>>(w, k);
    return cudaGetLastError() == cudaSuccess;
}

void q8_act(const float* x, size_t ldx, int ncol, int k, int8_t* xq, float* xd, cudaStream_t s) {
    act2_kernel<<<dim3((unsigned) ((k + 255) / 256), (unsigned) ncol), 256, 0, s>>>(x, ldx, k, xq, xd);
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

const char* variant_name(int v) {
    static const char* names[] = {"v1 R1 W4",    "v2 R1 W4",    "v2 R2 W4",    "v2 R4 W4",   "v2 R1 W2",
                                  "v2 R2 W2",    "v2 R1 W4 nt", "v2 R2 W4 nt", "v2 R2 W8",   "v2 R1 W8",
                                  "v1 nt u4",    "v1 nt u8",    "v1 nt u2",    "v1 u8",
                                  "v3 R2 W4",    "v3 R4 W4",    "v3 R2 W2",    "v3 R4 W2",   "v3 R8 W2",
                                  "v3 R2 W8"};
    return v >= 0 && v < kVariants ? names[v] : nullptr;
}

bool gemv_variant(int v, const uint8_t* w, int n, int k, const int8_t* xq, const float* xd, int ncol, float* y,
                  size_t ldy, cudaStream_t s) {
    if (ncol < 1 || ncol > kMaxCols || k % 256 != 0) return false;
    switch (v) {
        case 0: return gemv(w, n, k, xq, xd, ncol, y, ldy, s);
        case 1: launch2c<1, 4, false>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 2: launch2c<2, 4, false>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 3: launch2c<4, 4, false>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 4: launch2c<1, 2, false>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 5: launch2c<2, 2, false>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 6: launch2c<1, 4, true>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 7: launch2c<2, 4, true>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 8: launch2c<2, 8, false>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 9: launch2c<1, 8, false>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 10: launch1c<true, 4>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 11: launch1c<true, 8>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 12: launch1c<true, 2>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 13: launch1c<false, 8>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 14: launch3c<2, 4>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 15: launch3c<4, 4>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 16: launch3c<2, 2>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 17: launch3c<4, 2>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 18: launch3c<8, 2>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 19: launch3c<2, 8>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        default: return false;
    }
    return true;
}

bool gemv_raw(const uint8_t* w, size_t rb, int n, int k, const int8_t* xq, const float* xd, int ncol, float* y,
              size_t ldy, cudaStream_t s) {
    if (ncol < 1 || ncol > kMaxCols || k % 256 != 0 || rb % 4 != 0 || rb < (size_t) k / 32 * 34 ||
        ((uintptr_t) w & 3) != 0)
        return false;
    // (ergo-gv-bench on an MI50: 4 rows a wave up to 8 columns, else 2; the k/v shapes (few rows) 1 row up to 2)
    if (n >= 4096) {
        if (ncol <= 8) launch_raw<4, 1>(w, n, k, xq, xd, ncol, y, ldy, s, rb);
        else launch_raw<2, 1>(w, n, k, xq, xd, ncol, y, ldy, s, rb);
    } else {
        if (ncol <= 2) launch_raw<1, 1>(w, n, k, xq, xd, ncol, y, ldy, s, rb);
        else launch_raw<2, 1>(w, n, k, xq, xd, ncol, y, ldy, s, rb);
    }
    return cudaGetLastError() == cudaSuccess;
}

const char* raw_variant_name(int v) {
    static const char* names[] = {"raw R1 u16", "raw R1 a4", "raw R2 a4", "raw R4 a4", "raw R2 u16", "raw R4 u16"};
    return v >= 0 && v < kRawVariants ? names[v] : nullptr;
}

bool gemv_raw_variant(int v, const uint8_t* w, int n, int k, const int8_t* xq, const float* xd, int ncol, float* y,
                      size_t ldy, cudaStream_t s) {
    if (ncol < 1 || ncol > kMaxCols || k % 256 != 0) return false;
    switch (v) {
        case 0: launch_raw<1, 0>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 1: launch_raw<1, 1>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 2: launch_raw<2, 1>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 3: launch_raw<4, 1>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 4: launch_raw<2, 0>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        case 5: launch_raw<4, 0>(w, n, k, xq, xd, ncol, y, ldy, s); break;
        default: return false;
    }
    return true;
}

}  // namespace ergo::gv
