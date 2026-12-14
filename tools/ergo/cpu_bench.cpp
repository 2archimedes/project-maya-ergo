// tools/ergo/cpu_bench.cpp - maya-ergo's CPU lane on Ergo-sized experts (IQ1_M up 8192 -> 4096, relu^2, IQ2_XXS down
// 4096 -> 8192; synthetic weights): ms an expert by thread count, pinning and the memory's NUMA node.
//   ergo-cpu-bench [experts_in_memory=48] [reps=40]
// Modes: "free" (threads unpinned, as the CPU lane is), "local" (pinned to the memory's node), "both" (pinned over
// both nodes), and "split" (two experts at once, one a node, each node's threads on its own expert).
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "ggml.h"
#include "../../src/ds4/ds4_gguf_cpu.hpp"

namespace dg = strata::ds4::gguf;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::vector<int> node_cpus(int node, bool ht) {   // gpubox: node 0 = 0-13,28-41, node 1 = 14-27,42-55
    std::vector<int> c;
    for (int i = 0; i < 14; ++i) c.push_back(node * 14 + i);
    if (ht)
        for (int i = 0; i < 14; ++i) c.push_back(28 + node * 14 + i);
    return c;
}

static void pin(int cpu) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}
static void unpin() {
    cpu_set_t s;
    CPU_ZERO(&s);
    for (int i = 0; i < 56; ++i) CPU_SET(i, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}

// a pool of threads (cpus empty: unpinned) running f(job) over n jobs (an atomic counter), the caller waiting
struct Pool {
    std::vector<std::thread> th;
    std::atomic<int> gen{0}, next{0}, done{0};
    std::atomic<bool> quit{false};
    int n = 0;
    const std::function<void(int)>* f = nullptr;
    explicit Pool(const std::vector<int>& cpus, int count) {
        for (int i = 0; i < count; ++i)
            th.emplace_back([this, i, cpus] {
                if (!cpus.empty()) pin(cpus[(size_t) i % cpus.size()]);
                else unpin();
                int seen = 0;
                for (;;) {
                    while (gen.load(std::memory_order_acquire) == seen && !quit.load()) std::this_thread::yield();
                    if (quit.load()) return;
                    seen = gen.load();
                    for (int j; (j = next.fetch_add(1)) < n;) (*f)(j);
                    done.fetch_add(1);
                }
            });
    }
    void run(int jobs, const std::function<void(int)>& fn) {
        n = jobs;
        f = &fn;
        next.store(0);
        done.store(0);
        gen.fetch_add(1, std::memory_order_release);
        while (done.load() < (int) th.size()) std::this_thread::yield();
    }
    ~Pool() {
        quit.store(true);
        for (auto& t : th) t.join();
    }
};

constexpr int kDim = 8192, kFF = 4096, kRows = 64;
constexpr int kUp = 29, kDown = 16;   // IQ1_M, IQ2_XXS

struct Ex {
    uint8_t* up;
    uint8_t* down;
};

// one expert on a pool: x (quantized) -> up rows -> relu^2 -> quant -> down rows -> y
static void expert(Pool& p, const Ex& e, size_t urb, size_t drb, int ua, int da, const void* xq, std::vector<float>& u,
                   std::vector<uint8_t>& hq, std::vector<float>& y) {
    const int GB = kFF / kRows, DB = kDim / kRows;
    std::function<void(int)> f1 = [&](int b) {
        const void* ap[1] = {xq};
        float* op[1] = {u.data()};
        dg::iq_cpu_rows(kUp, e.up, urb, kDim, ap, 1, op, b * kRows, (b + 1) * kRows);
    };
    p.run(GB, f1);
    for (int i = 0; i < kFF; ++i) {
        const float r = u[(size_t) i] > 0 ? u[(size_t) i] : 0;
        u[(size_t) i] = r * r;
    }
    dg::iq_cpu_quant(da, u.data(), kFF, hq.data());
    std::function<void(int)> f2 = [&](int b) {
        const void* hp[1] = {hq.data()};
        float* op[1] = {y.data()};
        dg::iq_cpu_rows(kDown, e.down, drb, kFF, hp, 1, op, b * kRows, (b + 1) * kRows);
    };
    p.run(DB, f2);
    (void) ua;
}

int main(int argc, char** argv) {
    const int NE = argc > 1 ? std::atoi(argv[1]) : 48, reps = argc > 2 ? std::atoi(argv[2]) : 40;
    const size_t urb = ggml_row_size((ggml_type) kUp, kDim), drb = ggml_row_size((ggml_type) kDown, kFF);
    const size_t eb = urb * kFF + drb * kDim;
    const int ua = dg::iq_cpu_act_type(kUp), da = dg::iq_cpu_act_type(kDown);
    std::printf("expert %.1f MB (up %zu B a row, down %zu B), activations %d / %d, %d experts a node\n", eb / 1e6, urb,
                drb, ua, da, NE);
    // the experts of each node: first touch by a thread pinned there, random bytes
    std::vector<Ex> ex[2];
    for (int node = 0; node < 2; ++node) {
        std::thread t([&, node] {
            pin(node_cpus(node, false)[0]);
            std::mt19937 rng(7 + node);
            for (int i = 0; i < NE; ++i) {
                uint8_t* m = (uint8_t*) mmap(nullptr, eb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                for (size_t b = 0; b < eb; b += 4) {
                    const uint32_t r = rng();
                    std::memcpy(m + b, &r, std::min<size_t>(4, eb - b));
                }
                // (sane fp16 scales are not needed for the timing; keep the values finite-ish: clear the top bits)
                for (size_t b = 1; b < eb; b += 2) m[b] &= 0x3b;
                ex[node].push_back({m, m + urb * kFF});
            }
        });
        t.join();
    }
    std::vector<float> x(kDim);
    for (int i = 0; i < kDim; ++i) x[(size_t) i] = std::sin(0.01f * i);
    std::vector<uint8_t> xq(dg::iq_cpu_act_type(kUp) == 15 ? kDim / 256 * 292 : 1 << 16);
    dg::iq_cpu_quant(ua, x.data(), kDim, xq.data());

    auto bench = [&](const char* name, const std::vector<int>& cpus, int nth, int mem_node) {
        Pool p(cpus, nth);
        std::vector<float> u(kFF), y(kDim);
        std::vector<uint8_t> hq(kFF / 256 * 292);
        for (int w = 0; w < 4; ++w) expert(p, ex[mem_node][(size_t) w % NE], urb, drb, ua, da, xq.data(), u, hq, y);
        const double t0 = now();
        for (int r = 0; r < reps; ++r) expert(p, ex[mem_node][(size_t) (r * 7) % NE], urb, drb, ua, da, xq.data(), u, hq, y);
        const double ms = 1e3 * (now() - t0) / reps;
        std::printf("%-6s threads %2d  memory node %d: %6.2f ms an expert  (%5.1f GB/s)\n", name, nth, mem_node, ms,
                    eb / 1e6 / ms);
    };
    std::vector<int> all;
    for (int i = 0; i < 56; ++i) all.push_back(i);
    for (int mem = 0; mem < 2; ++mem) {
        for (int n : {14, 28, 42, 56}) bench("free", {}, n, mem);
        bench("local", node_cpus(mem, false), 14, mem);
        bench("local", node_cpus(mem, true), 28, mem);
        std::vector<int> both = node_cpus(0, false), b1 = node_cpus(1, false);
        both.insert(both.end(), b1.begin(), b1.end());
        bench("both", both, 28, mem);
        bench("both", all, 56, mem);
    }
    // split: two experts at once, one on each node, each node's pool on its own (cores, then with hyperthreads)
    for (bool ht : {false, true}) {
        Pool p0(node_cpus(0, ht), ht ? 28 : 14), p1(node_cpus(1, ht), ht ? 28 : 14);
        std::vector<float> u0(kFF), y0(kDim), u1(kFF), y1(kDim);
        std::vector<uint8_t> h0(kFF / 256 * 292), h1(kFF / 256 * 292);
        const double t0 = now();
        for (int r = 0; r < reps; ++r) {
            std::thread a([&] {
                expert(p0, ex[0][(size_t) (r * 7) % NE], urb, drb, ua, da, xq.data(), u0, h0, y0);
            });
            expert(p1, ex[1][(size_t) (r * 7) % NE], urb, drb, ua, da, xq.data(), u1, h1, y1);
            a.join();
        }
        const double ms = 1e3 * (now() - t0) / reps;
        std::printf("split  threads %2d  two experts, one a node: %6.2f ms the pair = %.2f ms an expert\n", ht ? 56 : 28, ms,
                    ms / 2);
    }
    return 0;
}
