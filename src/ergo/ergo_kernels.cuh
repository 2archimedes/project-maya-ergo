// src/ergo/ergo_kernels.cuh - maya-ergo's own kernels (Amazon Ergo, llama.cpp's src/models/ergo.cpp in F32):
// per-head q / k RMSNorm with the rotary in llama.cpp's NORM layout (adjacent pairs) on the sliding-window layers and
// none on the full-attention ones, causal GQA attention with an optional sliding window, ReLU^2, the routed experts'
// own output norms, and the post-norm residual update.
//
// Layouts as maya-mm3's (mm3_kernels.cuh): rows of tokens, a token's heads back to back ([T][H][128]), the caches by
// position, [ctx][Hkv][128] BF16 for K and V of one layer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace ergo::k {

/// q [T][Hq][hd] in place: per-head RMSNorm (weight qn [hd]) then, if rope, llama.cpp's NORM rotary (pairs 2i, 2i + 1,
/// angle pos[t] * inv[i], i < hd / 2); k [T][Hkv][hd] the same (weight kn) and v as it is, both into the caches at row
/// pos[t] (BF16).  hd = 128.
void qk_norm_rope(float* q, const float* k, const float* v, const float* qn, const float* kn, const int* pos, int T,
                  int Hq, int Hkv, bool rope, const float* inv, float eps, uint16_t* kc, uint16_t* vc, cudaStream_t s);

/// out [T][Hq][hd] F32: each query head over its KV head's (Hq / Hkv query heads a KV head) cached keys j with
/// lo <= j <= pos[t], lo = window > 0 ? pos[t] - window + 1 : 0 (llama.cpp's LLAMA_SWA_TYPE_STANDARD) - softmax(q . k *
/// scale) . v, online in F32 over tiles of keys.  hd = 128.
void attn(const float* q, const uint16_t* kc, const uint16_t* vc, const int* pos, int T, int Hq, int Hkv, int window,
          float scale, float* out, cudaStream_t s);

/// y = max(x, 0)^2 over n values (y may be x); y16 (if given) the same as FP16.
void relu2(const float* x, size_t n, float* y, uint16_t* y16, cudaStream_t s);

/// The routed experts' own output norms (ffn_post_exp_norm): for token t's pick i (T x K picks) the expert output row
/// y[inv[t * K + i]] (D values) = rms(row) * pn[top[t * K + i]] (pn [n_exp][D]), in place.
void expert_norm(float* y, const int* inv, const int* top, const float* pn, int T, int K, int D, float eps,
                 cudaStream_t s);

/// h[t] = rms(x[t]) * w + h[t] * rs (the branch's post norm, the residual's scale: rows of D); x and h distinct.
void post_residual(const float* x, const float* w, const float* rs, int T, int D, float eps, float* h, cudaStream_t s);

}  // namespace ergo::k
