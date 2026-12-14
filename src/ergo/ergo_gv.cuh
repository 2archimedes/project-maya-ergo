// src/ergo/ergo_gv.cuh - maya-ergo's dense Q8_0 GEMVs for AMD gfx906 (MAYA_ERGO_GV=1): the decode's attention,
// shared expert and head matrices (Q8_0 in the HumanjavaEnterprises GGUF) on 64-lane wavefronts with 16-byte loads.
//
// The rows are repacked in place once at load (q8_repack): a Q8_0 row of k values (k / 32 blocks of {fp16 d, int8
// q[32]}, 34 bytes each) becomes {int8 q[k], fp16 d[k / 32]} - the same bytes a row, the values 16-byte aligned (when
// the row's bytes, 34 k / 32, are a multiple of 16: k % 256 == 0).  The activations are int8 a 32 values with an F32
// scale (q8_act, the device's usual rounding: d = amax / 127, q = round(x / d)); y[c][r] = sum over blocks
// d_w d_x (q_w . q_x), the integer dots by v_dot4_i32_i8.  Not the mm3_gv kernels' bits (another order of the sums).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ergo::gv {

constexpr int kMaxCols = 16;

/// A Q8_0 matrix's n rows of k values (k % 256 == 0) repacked in place (see above); true when the kernel ran.
bool q8_repack(uint8_t* w, int n, int k, cudaStream_t s);
/// ncol activations (rows ldx apart) of k values -> int8 xq [ncol][k] and the scales xd [ncol][k / 32].
void q8_act(const float* x, size_t ldx, int ncol, int k, int8_t* xq, float* xd, cudaStream_t s);
/// y[c][r] (rows ldy apart) = row r of the repacked w . activation c, r < n, c < ncol <= kMaxCols.
bool gemv(const uint8_t* w, int n, int k, const int8_t* xq, const float* xd, int ncol, float* y, size_t ldy,
          cudaStream_t s);

}  // namespace ergo::gv
