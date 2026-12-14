// tools/ergo/gv_bench.cu - maya-ergo's dense Q8_0 GEMV on one GPU: maya's mv (mm3_gv / ds4_iq, the current path)
// against ergo_gv (MAYA_ERGO_GV) on Ergo's shapes, synthetic weights: time, GB/s, error against an F64 host reference.
//   ergo-gv-bench [device=0] [reps=40]
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../../src/ergo/ergo_gv.cuh"
#include "../../src/mm3/mm3_exl3.hpp"

namespace x3 = strata::mm3::exl3;

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

int main(int argc, char** argv) {
    const int dev = argc > 1 ? std::atoi(argv[1]) : 0, reps = argc > 2 ? std::atoi(argv[2]) : 40;
    CK(cudaSetDevice(dev));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    struct Shape {
        const char* name;
        int n, k;
    };
    const Shape shapes[] = {{"q/o/shared 8192x8192", 8192, 8192},
                            {"k/v 1024x8192", 1024, 8192},
                            {"dense up 32768x8192", 32768, 8192},
                            {"dense down 8192x32768", 8192, 32768}};
    std::mt19937 rng(11);
    int8_t* gxq;
    float* gxd;
    CK(cudaMalloc(&gxq, (size_t) 16 * 32768));
    CK(cudaMalloc(&gxd, (size_t) 16 * 32768 / 32 * 4));
    for (const Shape& sh : shapes) {
        const int n = sh.n, k = sh.k, nb = k / 32;
        const size_t rb = (size_t) nb * 34, bytes = rb * n;
        std::vector<uint8_t> hw(bytes);
        std::uniform_int_distribution<int> qd(-127, 127);
        std::uniform_real_distribution<float> dd(0.0005f, 0.01f);
        for (int r = 0; r < n; ++r)
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = &hw[(size_t) r * rb + (size_t) b * 34];
                const __half h = __float2half(dd(rng));
                std::memcpy(p, &h, 2);
                for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (int8_t) qd(rng);
            }
        const int NCmax = 16;
        std::vector<float> hx((size_t) NCmax * k);
        std::normal_distribution<float> xn(0.0f, 1.0f);
        for (float& v : hx) v = xn(rng);
        uint8_t *dw0, *dw1;
        float *dx, *dy0, *dy1;
        CK(cudaMalloc(&dw0, bytes));
        CK(cudaMalloc(&dw1, bytes));
        CK(cudaMalloc(&dx, hx.size() * 4));
        CK(cudaMalloc(&dy0, (size_t) NCmax * n * 4));
        CK(cudaMalloc(&dy1, (size_t) NCmax * n * 4));
        CK(cudaMemcpy(dw0, hw.data(), bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dw1, hw.data(), bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        if (!ergo::gv::q8_repack(dw1, n, k, s)) {
            std::printf("%s: repack refused\n", sh.name);
            continue;
        }
        CK(cudaStreamSynchronize(s));
        x3::Mat m;
        m.fmt = 4;
        m.raw = dw0;
        m.gg_type = 8;
        m.k = k;
        m.n = n;
        auto old_mv = [&](int nc) {
            const int cols = std::max(1, x3::mv_cols(m));
            for (int c0 = 0; c0 < nc; c0 += cols) {
                x3::MvJob j;
                j.m = &m;
                j.xf = dx + (size_t) c0 * k;
                j.y = dy0 + (size_t) c0 * n;
                j.ncol = std::min(cols, nc - c0);
                j.xf_cs = (size_t) k;
                j.y_cs = (size_t) n;
                if (!x3::mv(&j, 1, s)) return false;
            }
            return true;
        };
        auto new_mv = [&](int nc) {
            ergo::gv::q8_act(dx, (size_t) k, nc, k, gxq, gxd, s);
            return ergo::gv::gemv(dw1, n, k, gxq, gxd, nc, dy1, (size_t) n, s);
        };
        // the F64 reference of the first rows
        const int RR = 64;
        for (int nc : {1, 4, 8, 16}) {
            if (k > 16384 && nc > 1) {}
            double t[2] = {0, 0};
            bool ok[2] = {true, true};
            for (int which = 0; which < 2; ++which) {
                for (int w = 0; w < 3; ++w) ok[which] = ok[which] && (which == 0 ? old_mv(nc) : new_mv(nc));
                CK(cudaEventRecord(e0, s));
                for (int r = 0; r < reps; ++r) ok[which] = ok[which] && (which == 0 ? old_mv(nc) : new_mv(nc));
                CK(cudaEventRecord(e1, s));
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                t[which] = ms / reps;
            }
            std::vector<float> y0((size_t) nc * n), y1((size_t) nc * n);
            CK(cudaMemcpy(y0.data(), dy0, y0.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(y1.data(), dy1, y1.size() * 4, cudaMemcpyDeviceToHost));
            double e_old = 0, e_new = 0, norm = 0;
            for (int c = 0; c < nc; ++c)
                for (int r = 0; r < RR; ++r) {
                    double ref = 0;
                    for (int b = 0; b < nb; ++b) {
                        const uint8_t* p = &hw[(size_t) r * rb + (size_t) b * 34];
                        __half h;
                        std::memcpy(&h, p, 2);
                        const double d = (double) __half2float(h);
                        for (int i = 0; i < 32; ++i)
                            ref += d * (double) (int8_t) p[2 + i] * (double) hx[(size_t) c * k + (size_t) b * 32 + i];
                    }
                    e_old = std::max(e_old, std::fabs(y0[(size_t) c * n + r] - ref));
                    e_new = std::max(e_new, std::fabs(y1[(size_t) c * n + r] - ref));
                    norm = std::max(norm, std::fabs(ref));
                }
            std::printf("%-22s cols %2d: mv %7.3f ms (%5.0f GB/s)%s | ergo_gv %7.3f ms (%5.0f GB/s)%s | max err / max |y|: "
                        "%.2e vs %.2e\n",
                        sh.name, nc, t[0], bytes / 1e6 / t[0], ok[0] ? "" : " FAILED", t[1], bytes / 1e6 / t[1],
                        ok[1] ? "" : " FAILED", e_old / norm, e_new / norm);
        }
        CK(cudaFree(dw0));
        CK(cudaFree(dw1));
        CK(cudaFree(dx));
        CK(cudaFree(dy0));
        CK(cudaFree(dy1));
    }
    return 0;
}
