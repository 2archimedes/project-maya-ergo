// src/ergo/ergo_model.cu - maya-ergo's model: Amazon Ergo (llama.cpp's `ergo` GGUF, tools/ergo/pack_gguf.py) behind
// maya-mm3's Model interface (src/mm3/mm3_model.hpp), so mm3_main.cpp - the engine protocol, --serve, the test modes -
// runs it as it is.
//
// v1: the prompt path only, for every forward (a token too): one conversation, no DSpark draft, no CPU lane, no
// tensor parallel, no vision.  A layer, as llama.cpp's src/models/ergo.cpp:
//   x = rms(h) w_attn;  q, k, v = x Wq, x Wk, x Wv (the GGUF's attn_qkv, split by rows in the pack)
//   per-head RMSNorm of q, k;  RoPE (NORM: adjacent pairs) on the sliding-window layers, none on the full ones
//   attention (causal; window 512 on the sliding layers) -> o = attn Wo
//   h1 = rms(o) w_post_attn + h * attn_resid_scale
//   x = rms(h1) w_ffn;  layer 0: relu^2 MLP;  else sigmoid router + bias -> top 8, renormalised, x 2.828; each routed
//   expert relu^2(x Wup) Wdown, rms-normed with its own row of ffn_post_exp_norm, weighted, summed; + the shared
//   expert relu^2 MLP rms-normed (ffn_post_shexp_norm)
//   h2 = rms(ffn) w_post_ffw + h1 * ffn_resid_scale
// The routed experts run on maya-mm3's GGUF set kernels (ds4_iq): Ergo has no gate matrix, so each expert's blob is
// up | down with the gate role pointing at up, and limit -1 selects relu(g) relu(u) = relu(u)^2 there (ds4_iq.cu's
// swigluoai).  Experts that do not fit in VRAM are staged through each GPU's slots a chunk at a time.
#include "../mm3/mm3_model.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <fcntl.h>
#include <unistd.h>
#include <atomic>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "../ds4/ds4_gguf_cpu.hpp"
#include "../mm3/mm3_cands.hpp"
#include "../mm3/mm3_cpu.hpp"
#include "../mm3/mm3_env.hpp"
#include "../mm3/mm3_exl3.hpp"
#include "ergo_gv.cuh"
#include "../mm3/mm3_gguf.cuh"
#include "../mm3/mm3_gguf_host.hpp"
#include "../mm3/mm3_kernels.cuh"
#include "../mm3/mm3_os.hpp"
#include "../mm3/mm3_pack.hpp"
#include "../mm3/mm3_tp.hpp"
#include "ergo_kernels.cuh"

namespace mm3 {
namespace x3 = maya::mm3::exl3;

// maya-ergo's CPU lane threads: one a physical core (the first logical CPU of each core, both sockets - the IQ experts'
// dots are compute bound: tools/ergo/cpu_bench.cpp measured 28 threads pinned so at 0.60-0.65 ms an Ergo expert, the
// same threads unpinned 0.81-1.03 ms, hyperthreads no faster), pinned unless MAYA_ERGO_CPU_PIN=0.  A job runs on the
// workers (the caller waits); between jobs the workers spin briefly, then sleep.
class ErgoPool {
public:
    ErgoPool(int n, bool pin_threads) {
        std::vector<int> cpus = pin_threads ? cores() : std::vector<int>{};
        if (n <= 0) n = cpus.empty() ? std::max(1, (int) std::thread::hardware_concurrency() / 2) : (int) cpus.size();
        pinned_ = !cpus.empty();
        for (int i = 0; i < n; ++i)
            th_.emplace_back([this, i, cpus] {
                if (!cpus.empty()) {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    CPU_SET(cpus[(size_t) i % cpus.size()], &set);
                    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
                }
                work();
            });
    }
    ~ErgoPool() {
        {
            std::lock_guard<std::mutex> g(m_);
            quit_ = true;
            gen_.fetch_add(1);
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int threads() const { return (int) th_.size(); }
    bool pinned() const { return pinned_; }
    void parallel_for(int n, const std::function<void(int)>& f) {
        if (n <= 0) return;
        f_ = &f;
        n_ = n;
        next_.store(0);
        done_.store(0);
        {
            std::lock_guard<std::mutex> g(m_);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        while (done_.load(std::memory_order_acquire) < (int) th_.size()) std::this_thread::yield();
    }
    // the first logical CPU of each physical core this process may run on (sysfs topology)
    static std::vector<int> cores() {
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) return {};
        std::vector<int> out;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &allowed)) continue;
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
            std::string sib;
            if (!(f >> sib)) {
                out.push_back(c);
                continue;
            }
            const int first = std::atoi(sib.c_str());   // ("0,28" or "0-1": the lowest first)
            if (first == c) out.push_back(c);
        }
        return out;
    }

private:
    void work() {
        int seen = 0;
        for (;;) {
            int spins = 0;
            while (gen_.load(std::memory_order_acquire) == seen) {
                if (++spins < 20000) {
                    std::this_thread::yield();
                    continue;
                }
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return gen_.load() != seen; });
            }
            seen = gen_.load(std::memory_order_acquire);
            if (quit_) return;
            for (int j; (j = next_.fetch_add(1)) < n_;) (*f_)(j);
            done_.fetch_add(1, std::memory_order_release);
        }
    }
    std::vector<std::thread> th_;
    std::mutex m_;
    std::condition_variable cv_;
    std::atomic<int> gen_{0}, next_{0}, done_{0};
    int n_ = 0;
    const std::function<void(int)>* f_ = nullptr;
    bool quit_ = false, pinned_ = false;
};
namespace ek = ::ergo::k;

#define CK(call)                                                                       \
    do {                                                                               \
        const cudaError_t e_ = (call);                                                 \
        if (e_ != cudaSuccess) {                                                       \
            err = std::string(#call) + ": " + cudaGetErrorString(e_);                  \
            return false;                                                              \
        }                                                                              \
    } while (0)
#define CB(call)                                                                       \
    do {                                                                               \
        const cublasStatus_t b_ = (call);                                              \
        if (b_ != CUBLAS_STATUS_SUCCESS) {                                             \
            err = std::string(#call) + ": cublas status " + std::to_string((int) b_);  \
            return false;                                                              \
        }                                                                              \
    } while (0)

namespace {

constexpr size_t kAlign = 256;
constexpr int kHeadRows = 32;   // the output head's rows a GEMM
constexpr int kMvRows = 16;     // a forward of this many tokens or fewer: the dense matrices on the GEMV (mv)
constexpr int kGvMaxK = 32768;   // MAYA_ERGO_GV: the dense GEMVs' inputs at most (Ergo's dense ff)
constexpr int kMvMaxK = 16384;  // (mm3_gguf.cu's kMaxQK: a GEMV's inputs at most)
constexpr int kWinMax = 16;      // the fast decode's windows (the verify of a prompt lookup's drafts): 2..16 tokens
size_t up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Geo {
    int dim = 0, n_layers = 0, n_head = 0, n_kv = 0, hd = 0, vocab = 0, n_exp = 0, k_exp = 0, ff = 0, ff_dense = 0,
        ff_shared = 0, window = 0, bos = 0, eos = 0;
    float theta = 0, eps = 0, scale = 1;
    std::vector<int> moe, swa;
    bool read(const Pack& p, std::string& err) {
        auto no = [&](const std::string& why) {
            err = "ergo pack: " + why;
            return false;
        };
        if (p.str("arch") != "ergo") return no("not an Ergo pack (tools/ergo/pack_gguf.py writes one: arch ergo)");
        dim = (int) p.num("hidden_size");
        n_layers = (int) p.num("num_hidden_layers");
        n_head = (int) p.num("num_attention_heads");
        n_kv = (int) p.num("num_key_value_heads");
        hd = (int) p.num("head_dim");
        vocab = (int) p.num("vocab_size");
        n_exp = (int) p.num("num_local_experts");
        k_exp = (int) p.num("num_experts_per_tok");
        ff = (int) p.num("intermediate_size");
        ff_dense = (int) p.num("dense_intermediate_size");
        ff_shared = (int) p.num("shared_intermediate_size");
        window = (int) p.num("sliding_window");
        theta = (float) p.num("rope_theta");
        eps = (float) p.num("rms_norm_eps");
        scale = (float) p.num("routed_scaling_factor", 1.0);
        bos = (int) p.num("bos_token_id");
        eos = (int) p.num("eos_token_id");
        moe = p.ints("moe_layer_freq");
        swa = p.ints("sliding_window_pattern");
        if (hd != 128 || (int) p.num("value_head_dim", hd) != hd) return no("head_dim 128 only");
        if (n_kv <= 0 || n_head % n_kv != 0) return no("query heads not a multiple of the KV heads");
        if ((int) moe.size() != n_layers || (int) swa.size() != n_layers) return no("layer lists not of num_hidden_layers");
        if (k_exp < 1 || k_exp > 8 || n_exp < k_exp || n_exp > 256) return no("experts: top 1..8 of at most 256");
        if (p.num("expert_gating_func", 2) != 2) return no("expert_gating_func not sigmoid (2)");
        if (p.num("expert_weights_norm", 1) == 0) return no("expert_weights_norm 0 (unnormalised weights) not covered");
        if (p.str("rope_type", "norm") != "norm") return no("rope_type not norm");
        if (p.str("format") != "gguf") return no("format not gguf");
        return true;
    }
};

struct Src {
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    int fu = -1, fd = -1;          // their files (the pack's index) and offsets, for the load's pread path
    uint64_t ou = 0, od = 0;
};

struct Layer {
    int dev = 0;
    bool moe = false, swa = false;
    float *an = nullptr, *qn = nullptr, *kn = nullptr, *pan = nullptr, *ars = nullptr, *fn = nullptr, *pfn = nullptr,
          *frs = nullptr;
    x3::Mat q, k, v, o, up, down, su, sd;
    float *gate = nullptr, *bias = nullptr, *pen = nullptr, *psn = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr;
    x3::ExpertLayout lay;
    size_t blob = 0, up_bytes = 0, down_bytes = 0;
    std::vector<Src> src;
    std::vector<int> res_slot;     // expert -> its slot in the resident region (-1: none)
    std::vector<int> res_ids;      // slot -> expert
    std::vector<uint8_t*> host_blob;   // expert -> its assembled blob in the pinned pool (nullptr: from the files)
    uint8_t* res_base = nullptr;
};

struct Dev {
    int id = 0;
    cudaStream_t s = nullptr;
    cublasHandle_t blas = nullptr;
    cudaEvent_t hop = nullptr;
    std::vector<int> layers;
    size_t free0 = 0;
    uint8_t* stg = nullptr;   // the staging slots
    size_t slot_bytes = 0;
    int n_slots = 0;
    std::vector<long long> slot_owner, slot_used;
    uint8_t* pin = nullptr;   // a pinned blob for the staging copies
    float* emb_h = nullptr;
    int *pos_h = nullptr, *top_h = nullptr;
    float* lg_h = nullptr;
    float *h = nullptr, *xn = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *att = nullptr, *ao = nullptr,
          *g = nullptr, *logit = nullptr, *w = nullptr, *y = nullptr, *sh = nullptr, *lg = nullptr;
    uint16_t *xn16 = nullptr, *att16 = nullptr, *h16 = nullptr;
    int *pos = nullptr, *top = nullptr, *rowidx = nullptr, *invrow = nullptr, *bounds = nullptr;
    // the fast decode (one token): the router's side stream, its input's event; the plan (8 blob pointers) pinned and on
    // the device; the routing's weights pinned; the identity rows 0..7 (expert_norm / moe_combine's inv)
    cudaStream_t s2 = nullptr;
    cudaEvent_t ev_x = nullptr;
    unsigned long long *plan_h = nullptr, *plan_d = nullptr;
    float* w_h = nullptr;
    int* inv_id = nullptr;
    // the window path: its groups (grp_ptr [128] u64, grp_start [129], grp_ent [128], n_groups) pinned and on the
    // device; the experts' activations h [kWinMax * 8][ff]
    uint8_t *win_h = nullptr, *win_d = nullptr;
    float* wh = nullptr;
    // MAYA_ERGO_GV: the activations of the dense GEMVs as int8 [16][kGvMaxK] with their scales, and which input
    // (pointer, rows, k) they hold - a matmul with same_x reuses them
    int8_t* gxq = nullptr;
    float* gxd = nullptr;
    const float* gx_src = nullptr;
    int gx_t = 0, gx_k = 0;
};

// a GGUF matrix onto the device as stored ([n][k] in a ggml block type)
x3::Mat upload_gg(const Pack& pk, const std::string& name, std::vector<void*>& owned, size_t& bytes, std::string& err) {
    x3::Mat m;
    const Tensor* t = pk.get(name);
    if (t == nullptr) {
        err = name + ": missing";
        return m;
    }
    const int ty = gg::type_of(t->dtype);
    if (t->shape.size() != 2 || ty <= 0 || !gg::dense_type(ty)) {
        err = name + ": a " + t->dtype + " tensor the GGUF kernels do not take as a matrix";
        return m;
    }
    m.fmt = gg::kFmtGG;
    m.gg_type = ty;
    m.n = (int) t->shape[0];
    m.k = (int) t->shape[1];
    const size_t rb = gg::row_bytes(ty, m.k);
    if (rb == 0 || t->bytes != rb * (size_t) m.n || m.k % 256 != 0) {
        err = name + ": " + std::to_string(t->bytes) + " bytes for [" + std::to_string(m.n) + "][" + std::to_string(m.k) +
              "] " + t->dtype;
        return m;
    }
    m.ld = (int) rb;
    void* d = nullptr;
    if (cudaMalloc(&d, t->bytes) != cudaSuccess) {
        err = name + ": out of device memory";
        return m;
    }
    owned.push_back(d);
    bytes += t->bytes;
    if (cudaMemcpy(d, pk.data(*t), t->bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = name + ": copy failed";
        return m;
    }
    mm3::os::drop_mapped(pk.data(*t), t->bytes);   // (on the GPU now: its file pages let go, as the experts)
    m.raw = d;
    return m;
}

// an F32 tensor of n values onto the device (want > 0: exactly that many)
float* upload_f32(const Pack& pk, const std::string& name, size_t want, std::vector<void*>& owned, size_t& bytes,
                  std::string& err) {
    const Tensor* t = pk.get(name);
    if (t == nullptr) {
        err = name + ": missing";
        return nullptr;
    }
    if (t->dtype != "F32" || (want > 0 && t->bytes != want * 4)) {
        err = name + ": " + t->dtype + " of " + std::to_string(t->bytes) + " bytes, not F32 [" + std::to_string(want) + "]";
        return nullptr;
    }
    void* d = nullptr;
    if (cudaMalloc(&d, t->bytes) != cudaSuccess) {
        err = name + ": out of device memory";
        return nullptr;
    }
    owned.push_back(d);
    bytes += t->bytes;
    if (cudaMemcpy(d, pk.data(*t), t->bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = name + ": copy failed";
        return nullptr;
    }
    return (float*) d;
}

}  // namespace

struct Model::Impl {
    Options o;
    Pack pk;
    Geo g;
    Stats st;
    std::vector<Layer> L;
    std::vector<Dev> D;
    std::vector<void*> owned;
    std::vector<int> owned_dev;
    x3::Mat head;
    float* norm1 = nullptr;
    int head_dev = 0;
    std::vector<float> inv_freq;
    std::vector<float*> inv_dev;
    long long fwd = 0;
    // routing statistics, a row a (layer, expert): picks by rank (1st .. 8th by router weight), the weights' sum,
    // where the pick found the expert (VRAM resident / a staging slot already holding it / staged from the pinned
    // pool / staged from the model's files) and the host time the file stagings took.  Written by save_profile
    // (serve: --profile-out, after every request) as a TSV
    struct XStat {
        long long rank[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        double wsum = 0;
        long long vram = 0, slot = 0, pool = 0, file = 0;
        double file_ms = 0, pool_mb = 0;
        long long cpu = 0;   // (MAYA_ERGO_CPU: computed on the CPU lane)
    };
    std::vector<XStat> xs;   // [layer * n_exp + expert]
    std::vector<std::vector<int>> prio;   // [layer]: experts in placement order (pack priority.txt; else by id)
    std::vector<std::vector<char>> kept;  // [layer][expert]: routable (the expert mask; default all)
    // the expert mask file ("<layer> e,e,..." a line; layers not listed keep all 256): MAYA_ERGO_ONLY=<file>, else the
    // pack's expert-mask.txt when there is one; MAYA_ERGO_ONLY=off (0, none): no mask, every expert routable
    std::string only_path;
    std::vector<int> n_kept;              // [layer]: how many (the first n_kept of prio, with a mask)
    XStat& xstat(int li, int e) { return xs[(size_t) li * g.n_exp + e]; }
    static float ffn_scale() {
        static const float v = [] {
            const char* e = ::mm3::env("ERGO_FFN_SCALE");
            const float f = e != nullptr ? (float) std::atof(e) : 0.25f;
            return f > 0.0f ? f : 1.0f;
        }();
        return v;
    }
    static void scale_dev(float* p, size_t n, float sc, std::string& err) {
        if (sc == 1.0f) return;
        std::vector<float> h(n);
        if (cudaMemcpy(h.data(), p, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "ffn scale: copy failed";
            return;
        }
        for (float& x : h) x *= sc;
        if (cudaMemcpy(p, h.data(), n * 4, cudaMemcpyHostToDevice) != cudaSuccess) err = "ffn scale: copy failed";
    }
    bool mask_router(int li, float* bias, std::string& err) const {
        if (only_path.empty()) return true;
        const char* path = only_path.c_str();
        std::ifstream f(path);
        if (!f) {
            err = std::string("MAYA_ERGO_ONLY ") + path + ": not readable";
            return false;
        }
        for (std::string line; std::getline(f, line);) {
            std::istringstream is(line);
            int l2;
            std::string lst;
            if (!(is >> l2 >> lst) || l2 != li) continue;
            std::vector<float> h((size_t) g.n_exp);
            if (cudaMemcpy(h.data(), bias, h.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "router mask: copy failed";
                return false;
            }
            std::vector<char> keep((size_t) g.n_exp, 0);
            std::istringstream ls(lst);
            for (std::string x; std::getline(ls, x, ',');) {
                const int e = std::atoi(x.c_str());
                if (e >= 0 && e < g.n_exp) keep[(size_t) e] = 1;
            }
            for (int e = 0; e < g.n_exp; ++e)
                if (!keep[(size_t) e]) h[(size_t) e] = -1e30f;
            if (cudaMemcpy(bias, h.data(), h.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "router mask: copy failed";
                return false;
            }
        }
        return true;
    }
    // the routing statistics as a TSV (see XStat): serve --profile-out after every request, and MAYA_ERGO_STATS
    // every MAYA_ERGO_STATS_EVERY s (default 120) and at shutdown, written to <path>.tmp then renamed
    bool write_stats(const std::string& path, std::string& err) const {
    // the routing statistics (see Impl::XStat): a row a (layer, expert) that has a pick or a staging
    std::ofstream f(path);
    if (!f) {
        err = path + ": cannot write";
        return false;
    }
    const Impl& m = *this;
    f << "layer\texpert\tplace\tpicks\tr1\tr2\tr3\tr4\tr5\tr6\tr7\tr8\tw_sum\tw_mean\tvram\tslot_hit\tpool_copy\t"
         "file_read\tfile_ms\tpool_mb\tcpu\n";
    for (int li = 0; li < m.g.n_layers; ++li) {
        const Layer& l = m.L[(size_t) li];
        if (!l.moe) continue;
        for (int e = 0; e < m.g.n_exp; ++e) {
            const XStat& x = m.xs[(size_t) li * m.g.n_exp + e];
            long long n = 0;
            for (long long r : x.rank) n += r;
            const char* place = l.res_slot[(size_t) e] >= 0                                   ? "vram"
                                : !l.host_blob.empty() && l.host_blob[(size_t) e] != nullptr ? "pool"
                                                                                               : "file";
            f << li << '\t' << e << '\t' << place << '\t' << n;
            for (long long r : x.rank) f << '\t' << r;
            f << '\t' << x.wsum << '\t' << (n ? x.wsum / (double) n : 0.0) << '\t' << x.vram << '\t' << x.slot << '\t'
              << x.pool << '\t' << x.file << '\t' << x.file_ms << '\t' << x.pool_mb << '\t' << x.cpu << '\n';
        }
    }
    if (!f) {
        err = path + ": write failed";
        return false;
    }
    return true;
}
    double stats_t = 0;
    void stats_tick(bool force) {
        const char* path = ::mm3::env("ERGO_STATS");
        if (path == nullptr || xs.empty()) return;
        const char* ev = ::mm3::env("ERGO_STATS_EVERY");
        const double every = ev != nullptr ? std::atof(ev) : 120.0;
        if (!force && now() - stats_t < every) return;
        stats_t = now();
        std::string err, tmp = std::string(path) + ".tmp";
        if (!write_stats(tmp, err) || std::rename(tmp.c_str(), path) != 0)
            std::fprintf(stderr, "maya-ergo: stats %s not written %s\n", path, err.c_str());
    }
    int last_done = 0;
    int chunk_run = 0;
    std::vector<std::string> info, vram;
    std::vector<uint8_t*> pool;   // the pinned pool of the experts not in VRAM, in chunks
    // MAYA_ERGO_CPU=1: a short forward's (at most MAYA_ERGO_CPU_MAX_T tokens, default 4: the decode) pooled experts
    // computed on the CPU lane from the pinned pool (ggml-cpu's dots, relu^2 between) while the GPU computes the
    // resident ones - instead of a DMA each into a staging slot.  Threads: --cpu-threads N (N - 1 workers besides the
    // caller), else one a physical core (CpuLane::auto_workers).  Off by default.
    std::unique_ptr<ErgoPool> lane;
    std::vector<maya::ds4::gguf::IqCpu> cfmt;   // [layer]
    int cpu_thr = -2, cpu_max_t = 0;
    bool win_ok = true;   // (MAYA_ERGO_WIN=0: windows on the prompt path)
    bool gv_on = false;   // MAYA_ERGO_GV=1: the dense Q8_0 GEMVs (T <= 16) on ergo_gv (src/ergo/ergo_gv.cu)
    unsigned long long gv_calls = 0;
    long long fast_tok_layers = 0;   // (the fast decode's MoE blocks)
    long long win_layers = 0, win_fallback = 0;   // (the window path's MoE blocks; those that took the prompt path)
    static constexpr size_t kWinEnt = (size_t) kWinMax * 8;
    static constexpr size_t kWinBytes = kWinEnt * 8 + (kWinEnt + 1) * 4 + kWinEnt * 4 + 16;
    float* cpu_x = nullptr;   // pinned [cpu_max_t][dim]
    float* cpu_y = nullptr;   // pinned [cpu_max_t * k_exp][dim]
    std::string tkey, tfile;
    size_t up_bytes = 0;

    int run_chunk() const { return chunk_run > 0 ? std::min(chunk_run, o.chunk) : o.chunk; }

    ~Impl() {
        stats_tick(true);
        close_load_files();
        for (Dev& d : D) {
            cudaSetDevice(d.id);
            cudaDeviceSynchronize();
        }
        for (size_t i = 0; i < owned.size(); ++i) {
            cudaSetDevice(owned_dev[i]);
            cudaFree(owned[i]);
        }
        for (Dev& d : D) {
            cudaSetDevice(d.id);
            if (d.pin) cudaFreeHost(d.pin);
            if (d.emb_h) cudaFreeHost(d.emb_h);
            if (d.pos_h) cudaFreeHost(d.pos_h);
            if (d.top_h) cudaFreeHost(d.top_h);
            if (d.lg_h) cudaFreeHost(d.lg_h);
            if (d.blas) cublasDestroy(d.blas);
            if (d.hop) cudaEventDestroy(d.hop);
            if (d.s) cudaStreamDestroy(d.s);
        }
        if (!pool.empty()) {
            cudaSetDevice(D.empty() ? 0 : D[0].id);
            for (uint8_t* c : pool) cudaFreeHost(c);
        }
        lane.reset();
        if (cpu_x) cudaFreeHost(cpu_x);
        if (cpu_y) cudaFreeHost(cpu_y);
    }

    template <class T>
    bool dalloc(int dev, T*& p, size_t n, std::string& err) {
        void* v = nullptr;
        if (cudaMalloc(&v, std::max<size_t>(n * sizeof(T), 16)) != cudaSuccess) {
            err = "CUDA" + std::to_string(dev) + ": out of device memory (" + std::to_string(n * sizeof(T) >> 20) + " MB)";
            return false;
        }
        owned.push_back(v);
        owned_dev.push_back(dev);
        p = (T*) v;
        return true;
    }
    void own(std::vector<void*>& ow, int dev) {
        for (void* x : ow) {
            owned.push_back(x);
            owned_dev.push_back(dev);
        }
        ow.clear();
    }

    static std::string N(int li) { return "blk." + std::to_string(li) + "."; }

    size_t tbytes(const std::string& name) const {
        const Tensor* t = pk.get(name);
        return t ? t->bytes : 0;
    }
    size_t dense_bytes(int li) const {
        const std::string n = N(li);
        size_t b = 0;
        for (const char* x : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_up.weight",
                              "ffn_down.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_inp.weight",
                              "ffn_post_exp_norm.weight"})
            b += tbytes(n + x);
        return b + 16 * (size_t) g.dim * 4;
    }
    size_t blob_of(int li) const {
        return g.moe[(size_t) li] ? up(tbytes(N(li) + "ffn_up_exps.0")) + up(tbytes(N(li) + "ffn_down_exps.0")) : 0;
    }

    bool expert_layout(Layer& l, int li, std::string& err) {
        const std::string n = N(li);
        const Tensor* u0 = pk.get(n + "ffn_up_exps.0");
        const Tensor* d0 = pk.get(n + "ffn_down_exps.0");
        const int tu = u0 ? gg::type_of(u0->dtype) : -1, td = d0 ? gg::type_of(d0->dtype) : -1;
        if (!u0 || !d0 || !gg::expert_type(tu) || !gg::expert_type(td) ||
            u0->bytes != (size_t) g.ff * gg::row_bytes(tu, g.dim) || d0->bytes != (size_t) g.dim * gg::row_bytes(td, g.ff)) {
            err = n + "ffn_up_exps / ffn_down_exps: not [ff][dim] / [dim][ff] expert matrices of a type the GGUF kernels "
                      "take (" + (u0 ? u0->dtype : std::string("missing")) + ", " + (d0 ? d0->dtype : std::string("missing")) + ")";
            return false;
        }
        l.up_bytes = u0->bytes;
        l.down_bytes = d0->bytes;
        l.src.assign((size_t) g.n_exp, {});
        for (int e = 0; e < g.n_exp; ++e) {
            const Tensor* tu_e = pk.get(n + "ffn_up_exps." + std::to_string(e));
            const Tensor* td_e = pk.get(n + "ffn_down_exps." + std::to_string(e));
            if (!tu_e || !td_e || tu_e->bytes != u0->bytes || td_e->bytes != d0->bytes || tu_e->dtype != u0->dtype ||
                td_e->dtype != d0->dtype) {
                err = n + "expert " + std::to_string(e) + ": missing, or not expert 0's type and size";
                return false;
            }
            l.src[(size_t) e].up = pk.data(*tu_e);
            l.src[(size_t) e].down = pk.data(*td_e);
            l.src[(size_t) e].fu = tu_e->file;
            l.src[(size_t) e].fd = td_e->file;
            l.src[(size_t) e].ou = tu_e->off;
            l.src[(size_t) e].od = td_e->off;
        }
        // the blob: up | down; the gate role reads up too (relu(u) relu(u), limit -1)
        l.lay = x3::ExpertLayout{};
        l.lay.fmt = gg::kFmtGG;
        l.lay.cb = 0;
        l.lay.trellis[0] = l.lay.suh[0] = l.lay.svh[0] = 0;
        l.lay.trellis[1] = l.lay.suh[1] = l.lay.svh[1] = 0;
        l.lay.trellis[2] = l.lay.suh[2] = l.lay.svh[2] = up(u0->bytes);
        l.lay.gg_type[0] = l.lay.gg_type[1] = tu;
        l.lay.gg_type[2] = td;
        l.blob = up(u0->bytes) + up(d0->bytes);
        return true;
    }
    // the source pages of an expert copied to VRAM or the pinned pool let go (as maya-mm3: the load would otherwise
    // keep the whole model in the page cache beside the pool and thrash).  MAYA_MM3_LOAD_DROP_PAGES=0: kept
    void drop_src(const Layer& l, int e) const {
        static const bool on = [] {
            const char* v = ::mm3::env("MM3_LOAD_DROP_PAGES");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (!on) return;
        const Src& s = l.src[(size_t) e];
        if (s.up) os::drop_mapped(s.up, l.up_bytes);
        if (s.down) os::drop_mapped(s.down, l.down_bytes);
    }

    void assemble(const Layer& l, int e, uint8_t* dst) const {
        std::memcpy(dst, l.src[(size_t) e].up, l.up_bytes);
        std::memcpy(dst + l.lay.trellis[2], l.src[(size_t) e].down, l.down_bytes);
    }

    // the load's copies (VRAM residents, the pinned pool) read with pread and then dropped from the page cache: no
    // page faults on the mapping, so no mmap-lock convoy and no mapped pages the kernel must evict under memory
    // pressure (the mapped copy stalled at 56 GB of a 69-78 GB pool on 94 GB).  Falls back to the mapping on a failure.
    // MAYA_ERGO_LOAD_MMAP=1: the mapping as before
    std::vector<int> lfd;   // the pack's files opened for the load's reads
    // the CPU lane's format of a layer's experts: iq_cpu_fmt's, without native_fmt's cap on the activation (its pool
    // buffers, not used here: Ergo's 8192-wide x is 9344 bytes as Q8_K) - the IQ types' activations are Q8_K
    bool cpu_fmt(const Layer& l, maya::ds4::gguf::IqCpu& f, std::string& e2) const {
        namespace dg = maya::ds4::gguf;
        constexpr int kQ8K = 15;           // GGML_TYPE_Q8_K
        constexpr size_t kQ8KBlock = 292;  // 256 values: d (f32), qs[256] (int8), bsums[16] (int16)
        f.tg = l.lay.gg_type[1];
        f.td = l.lay.gg_type[2];
        f.n_embd = g.dim;
        f.n_ff = g.ff;
        f.gu_act = dg::iq_cpu_act_type(f.tg);
        f.d_act = dg::iq_cpu_act_type(f.td);
        if (f.gu_act != kQ8K || f.d_act != kQ8K || g.dim % 256 || g.ff % 256) {
            e2 = "types " + std::to_string(f.tg) + "/" + std::to_string(f.td) + ": activation types " +
                 std::to_string(f.gu_act) + "/" + std::to_string(f.d_act) + " (only Q8_K ones here)";
            return false;
        }
        f.gu_row = l.up_bytes / (size_t) g.ff;
        f.d_row = l.down_bytes / (size_t) g.dim;
        f.act_bytes = (size_t) g.dim / 256 * kQ8KBlock;
        f.h_bytes = (size_t) g.ff / 256 * kQ8KBlock;
        return true;
    }
    void drop_file_pages() const {   // the model's files out of the page cache (POSIX_FADV_DONTNEED, whole files)
        for (int f : lfd)
            if (f >= 0) (void) ::posix_fadvise(f, 0, 0, POSIX_FADV_DONTNEED);
    }
    void open_load_files() {
        if (const char* v = ::mm3::env("ERGO_LOAD_MMAP"); v != nullptr && std::atoi(v) != 0) return;
        for (const std::string& f : pk.files) lfd.push_back(::open((pk.model_dir + "/" + f).c_str(), O_RDONLY | O_CLOEXEC));
    }
    void close_load_files() {
        for (int f : lfd)
            if (f >= 0) ::close(f);
        lfd.clear();
    }
    bool pread_all(int fi, uint64_t off, uint8_t* dst, size_t n, bool drop = true) const {
        if (fi < 0 || (size_t) fi >= lfd.size() || lfd[(size_t) fi] < 0) return false;
        const int f = lfd[(size_t) fi];
        for (size_t got = 0; got < n;) {
            const ssize_t r = ::pread(f, dst + got, n - got, (off_t) (off + got));
            if (r <= 0) return false;
            got += (size_t) r;
        }
        if (drop) (void) ::posix_fadvise(f, (off_t) off, (off_t) n, POSIX_FADV_DONTNEED);
        return true;
    }
    void load_copy(const Layer& l, int e, uint8_t* dst) const {
        const Src& s = l.src[(size_t) e];
        if (!lfd.empty() && pread_all(s.fu, s.ou, dst, l.up_bytes) &&
            pread_all(s.fd, s.od, dst + l.lay.trellis[2], l.down_bytes))
            return;
        assemble(l, e, dst);
        drop_src(l, e);
    }

    bool load(const Options& opt, std::string& err) {
        const double t0 = now();
        o = opt;
        // (v1: the prompt path for every forward, one conversation; the rest of maya-mm3's machinery not here)
        if (const char* gp = ::mm3::env("ERGO_PROF"); gp != nullptr && std::atoi(gp) != 0) gprof = true;
        if (const char* wv = ::mm3::env("ERGO_WIN"); wv != nullptr && std::atoi(wv) == 0) win_ok = false;
        if (const char* gv = ::mm3::env("ERGO_GV"); gv != nullptr && std::atoi(gv) != 0) {
            gv_on = true;
            info.push_back("NOTE: dense GEMVs: the Q8_0 matrices of a forward of at most 16 tokens on ergo_gv (the "
                           "GGUF rows as they are; MAYA_ERGO_GV=1)");
        }
        if (o.fast_decode)
            info.push_back("NOTE: fast decode: a one-token forward's routed experts on the decode kernels, one routing wait a "
                           "layer (--no-fast-decode: the prompt path)");
        if (o.dspark) info.push_back("NOTE: maya-ergo v1: no DSpark draft");
        o.dspark = false;
        o.vision = false;
        cpu_thr = o.cpu_threads;   // (MAYA_ERGO_CPU's lane)
        o.cpu_threads = -1;
        o.seqs = 1;
        o.kv_resident = 0;
        if (!o.ablate.empty()) info.push_back("NOTE: maya-ergo v1: --ablate not supported - off");
        o.ablate.clear();
        if (!pk.load(o.pack, err) || !g.read(pk, err)) return false;
        {
            const char* op = ::mm3::env("ERGO_ONLY");
            const std::string v = op != nullptr ? op : "";
            if (op == nullptr) {
                const std::string d = o.pack + "/expert-mask.txt";
                if (std::ifstream(d)) only_path = d;
            } else if (!(v.empty() || v == "off" || v == "0" || v == "none")) {
                only_path = v;
            }
        }
        {
            const char* ls = ::mm3::env("MM3_LT_STORE");
            gg::set_lt_store(ls != nullptr ? ls : (o.pack + "/lt-picks.txt").c_str());
            gg::set_gemm(o.prefill_gemm > 0 ? 1 : 0);
        }
        const Tensor* emb = pk.get("token_embd.weight");
        if (emb == nullptr || gg::host_row_bytes(emb->dtype, g.dim) * (size_t) g.vocab != emb->bytes) {
            err = "token_embd.weight: " + (emb ? emb->dtype + " of " + std::to_string(emb->bytes) + " bytes" : std::string("missing")) +
                  ", not [vocab][dim] in a type read here";
            return false;
        }
        info.push_back("weights: GGUF " + pk.str("quant_name", "?") + " (dense " + pk.str("gguf.dense", "?") + ", experts " +
                       pk.str("gguf.experts", "?") + "), " + std::to_string(g.n_layers) + " layers, " +
                       std::to_string(g.n_exp) + " experts top " + std::to_string(g.k_exp));
        int ndev = 0;
        CK(cudaGetDeviceCount(&ndev));
        if (o.gpus.empty())
            for (int i = 0; i < ndev; ++i) o.gpus.push_back(i);
        for (int id : o.gpus) {
            if (id < 0 || id >= ndev) {
                err = "no CUDA" + std::to_string(id);
                return false;
            }
            Dev d;
            d.id = id;
            CK(cudaSetDevice(id));
            CK(cudaStreamCreateWithFlags(&d.s, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&d.hop, cudaEventDisableTiming));
            CB(cublasCreate(&d.blas));
            CB(cublasSetStream(d.blas, d.s));
            CB(cublasSetMathMode(d.blas, CUBLAS_PEDANTIC_MATH));
            size_t fr = 0, tot = 0;
            CK(cudaMemGetInfo(&fr, &tot));
            d.free0 = fr;
            D.push_back(std::move(d));
        }
        // KV: full-length BF16 caches (v1; the sliding-window layers' ring later)
        const size_t kvpos = (size_t) g.n_kv * g.hd * 2 * 2;
        // the layers over the GPUs by what each needs (dense weights, all its experts, its caches) against each GPU's
        // free memory, the last GPU's less the output head
        {
            std::vector<double> w((size_t) g.n_layers), cap(D.size());
            for (int li = 0; li < g.n_layers; ++li)
                w[(size_t) li] = (double) dense_bytes(li) + (double) g.n_exp * (double) blob_of(li) +
                                 (double) o.max_ctx * (double) kvpos;
            double total = 0, wsum = 0;
            for (size_t i = 0; i < D.size(); ++i) {
                cap[i] = (double) D[i].free0;
                if (i + 1 == D.size()) cap[i] -= (double) tbytes("output.weight") + (double) kHeadRows * g.vocab * 4;
                cap[i] = std::max(cap[i], 0.05 * (double) D[i].free0);
                total += cap[i];
            }
            for (double x : w) wsum += x;
            L.assign((size_t) g.n_layers, {});
            const auto& sp = o.layer_split;
            if (!sp.empty() && (sp.size() + 1 != D.size() || !std::is_sorted(sp.begin(), sp.end()) || sp.front() < 1 ||
                                sp.back() >= g.n_layers)) {
                err = "--layer-split: " + std::to_string(D.size() - 1) + " increasing first layers in 1 .. " +
                      std::to_string(g.n_layers - 1);
                return false;
            }
            double acc = 0, wacc = 0;
            size_t di = 0;
            for (int li = 0; li < g.n_layers; ++li) {
                if (sp.empty()) {
                    const double mid = (wacc + 0.5 * w[(size_t) li]) / wsum * total;
                    wacc += w[(size_t) li];
                    while (di + 1 < D.size() && acc + cap[di] < mid) acc += cap[di++];
                } else {
                    while (di < sp.size() && li >= sp[di]) ++di;
                }
                L[(size_t) li].dev = (int) di;
                D[di].layers.push_back(li);
            }
        }
        inv_freq.resize((size_t) g.hd / 2);
        k::rope_inv_freq(g.theta, g.hd, inv_freq.data());
        inv_dev.resize(D.size());
        const int T = o.chunk;
        const int ffmax = std::max({g.ff_dense, g.ff_shared, g.ff});
        const int rows = T * g.k_exp;
        std::vector<void*> ow;
        for (size_t di = 0; di < D.size(); ++di) {
            Dev& d = D[di];
            const int dv = d.id;
            CK(cudaSetDevice(dv));
            auto A = [&](auto*& p, size_t n) { return dalloc(dv, p, n, err); };
            if (!A(d.h, (size_t) T * g.dim) || !A(d.xn, (size_t) T * g.dim) || !A(d.q, (size_t) T * g.n_head * g.hd) ||
                !A(d.k, (size_t) T * g.n_kv * g.hd) || !A(d.v, (size_t) T * g.n_kv * g.hd) ||
                !A(d.att, (size_t) T * g.n_head * g.hd) || !A(d.ao, (size_t) T * g.dim) ||
                !A(d.g, (size_t) T * ffmax) || !A(d.logit, (size_t) T * g.n_exp) || !A(d.w, (size_t) T * g.k_exp) ||
                !A(d.y, (size_t) rows * g.dim) || !A(d.sh, (size_t) T * g.dim) || !A(d.xn16, (size_t) T * g.dim) ||
                !A(d.att16, (size_t) T * g.n_head * g.hd) ||
                !A(d.h16, std::max((size_t) rows * g.ff, (size_t) T * ffmax)) || !A(d.pos, (size_t) T) ||
                !A(d.top, (size_t) T * g.k_exp) || !A(d.rowidx, (size_t) rows) || !A(d.invrow, (size_t) rows) ||
                !A(d.bounds, (size_t) g.n_exp + 1) || !A(inv_dev[di], inv_freq.size()))
                return false;
            CK(cudaMemcpy(inv_dev[di], inv_freq.data(), inv_freq.size() * 4, cudaMemcpyHostToDevice));
            if (!gg::prepare(d.s)) {
                err = "CUDA" + std::to_string(dv) + ": the GGUF kernels' scratch did not fit";
                return false;
            }
            if (!x3::prepare(d.s)) {
                err = "CUDA" + std::to_string(dv) + ": the kernels' scratch did not fit";
                return false;
            }
            for (int li : d.layers) {
                Layer& l = L[(size_t) li];
                const std::string n = N(li);
                const size_t D1 = (size_t) g.dim;
                l.moe = g.moe[(size_t) li] != 0;
                l.swa = g.swa[(size_t) li] != 0;
                size_t& b = up_bytes;
                l.an = upload_f32(pk, n + "attn_norm.weight", D1, ow, b, err);
                if (err.empty()) l.qn = upload_f32(pk, n + "attn_q_norm.weight", (size_t) g.hd, ow, b, err);
                if (err.empty()) l.kn = upload_f32(pk, n + "attn_k_norm.weight", (size_t) g.hd, ow, b, err);
                if (err.empty()) l.pan = upload_f32(pk, n + "post_attention_norm.weight", D1, ow, b, err);
                if (err.empty()) l.ars = upload_f32(pk, n + "attn_resid_scale.weight", D1, ow, b, err);
                if (err.empty()) l.fn = upload_f32(pk, n + "ffn_norm.weight", D1, ow, b, err);
                if (err.empty()) scale_dev(l.fn, D1, ffn_scale(), err);
                if (err.empty()) l.pfn = upload_f32(pk, n + "post_ffw_norm.weight", D1, ow, b, err);
                if (err.empty()) l.frs = upload_f32(pk, n + "ffn_resid_scale.weight", D1, ow, b, err);
                if (err.empty()) l.q = upload_gg(pk, n + "attn_q.weight", ow, b, err);
                if (err.empty()) l.k = upload_gg(pk, n + "attn_k.weight", ow, b, err);
                if (err.empty()) l.v = upload_gg(pk, n + "attn_v.weight", ow, b, err);
                if (err.empty()) l.o = upload_gg(pk, n + "attn_output.weight", ow, b, err);
                if (!l.moe) {
                    if (err.empty()) l.up = upload_gg(pk, n + "ffn_up.weight", ow, b, err);
                    if (err.empty()) l.down = upload_gg(pk, n + "ffn_down.weight", ow, b, err);
                } else {
                    if (err.empty()) l.gate = upload_f32(pk, n + "ffn_gate_inp.weight", (size_t) g.n_exp * D1, ow, b, err);
                    if (err.empty()) scale_dev(l.gate, (size_t) g.n_exp * D1, 1.0f / ffn_scale(), err);
                    if (err.empty()) l.bias = upload_f32(pk, n + "exp_probs_b.bias", (size_t) g.n_exp, ow, b, err);
                    if (err.empty()) mask_router(li, l.bias, err);
                    if (err.empty()) l.pen = upload_f32(pk, n + "ffn_post_exp_norm.weight", (size_t) g.n_exp * D1, ow, b, err);
                    if (err.empty()) l.psn = upload_f32(pk, n + "ffn_post_shexp_norm.weight", D1, ow, b, err);
                    if (err.empty()) l.su = upload_gg(pk, n + "ffn_up_shexp.weight", ow, b, err);
                    if (err.empty()) l.sd = upload_gg(pk, n + "ffn_down_shexp.weight", ow, b, err);
                    if (err.empty() && expert_layout(l, li, err)) d.slot_bytes = std::max(d.slot_bytes, l.blob);
                }
                own(ow, dv);
                if (!err.empty()) return false;
                if (l.q.n != g.n_head * g.hd || l.k.n != g.n_kv * g.hd || l.v.n != g.n_kv * g.hd || l.o.k != g.n_head * g.hd) {
                    err = n + "attention: matrices not of the geometry";
                    return false;
                }
                const size_t kvrows = (size_t) o.max_ctx * g.n_kv * g.hd;
                if (!A(l.kc, kvrows) || !A(l.vc, kvrows)) return false;
            }
            if (di + 1 == D.size()) {
                head_dev = (int) di;
                if (!A(d.lg, (size_t) kHeadRows * g.vocab)) return false;
                CK(cudaMallocHost(&d.lg_h, (size_t) kHeadRows * g.vocab * sizeof(float)));
                norm1 = upload_f32(pk, "output_norm.weight", (size_t) g.dim, ow, up_bytes, err);
                if (err.empty()) head = upload_gg(pk, "output.weight", ow, up_bytes, err);
                own(ow, dv);
                if (!err.empty()) return false;
            }
            if (d.slot_bytes > 0) {
                d.n_slots = std::max(8, o.staging);
                if (!A(d.stg, (size_t) d.n_slots * d.slot_bytes)) return false;
                d.slot_owner.assign((size_t) d.n_slots, -1);
                d.slot_used.assign((size_t) d.n_slots, -1);
                CK(cudaMallocHost(&d.pin, d.slot_bytes));
            }
            CK(cudaMallocHost(&d.pos_h, (size_t) T * sizeof(int)));
            CK(cudaMallocHost(&d.top_h, (size_t) T * g.k_exp * sizeof(int)));
            if (o.fast_decode) {
                CK(cudaStreamCreateWithFlags(&d.s2, cudaStreamNonBlocking));
                CK(cudaEventCreateWithFlags(&d.ev_x, cudaEventDisableTiming));
                CK(cudaMallocHost(&d.plan_h, 16 * sizeof(unsigned long long)));
                CK(cudaMallocHost(&d.w_h, (size_t) kWinMax * g.k_exp * sizeof(float)));
                CK(cudaMallocHost(&d.win_h, kWinBytes));
                if (!dalloc(d.id, d.plan_d, 16, err) || !dalloc(d.id, d.inv_id, (size_t) kWinMax * g.k_exp, err) ||
                    !dalloc(d.id, d.win_d, kWinBytes, err) || !dalloc(d.id, d.wh, (size_t) kWinMax * g.k_exp * g.ff, err))
                    return false;
                if (gv_on && (!dalloc(d.id, d.gxq, (size_t) ergo::gv::kMaxCols * kGvMaxK, err) ||
                              !dalloc(d.id, d.gxd, (size_t) ergo::gv::kMaxCols * kGvMaxK / 32, err)))
                    return false;
                std::vector<int> id((size_t) kWinMax * g.k_exp);
                for (size_t i = 0; i < id.size(); ++i) id[i] = (int) i;
                CK(cudaMemcpy(d.inv_id, id.data(), id.size() * 4, cudaMemcpyHostToDevice));
            }
            if (L[0].dev == (int) di) CK(cudaMallocHost(&d.emb_h, (size_t) T * g.dim * sizeof(float)));
        }
        // the placement order a layer: pack priority.txt ("<layer> e,e,..." - listed ones first, the rest by id after)
        prio.assign((size_t) g.n_layers, {});
        {
            const char* pe = ::mm3::env("ERGO_PRIORITY");   // (MAYA_ERGO_PRIORITY: another file)
            std::ifstream pf(pe != nullptr ? std::string(pe) : o.pack + "/priority.txt");
            int np = 0;
            for (std::string line; std::getline(pf, line);) {
                std::istringstream is(line);
                int li;
                std::string lst;
                if (!(is >> li >> lst) || li < 0 || li >= g.n_layers) continue;
                std::istringstream ls(lst);
                std::vector<char> seen((size_t) g.n_exp, 0);
                for (std::string x; std::getline(ls, x, ',');) {
                    const int e = std::atoi(x.c_str());
                    if (e >= 0 && e < g.n_exp && !seen[(size_t) e]) {
                        prio[(size_t) li].push_back(e);
                        seen[(size_t) e] = 1;
                    }
                }
                ++np;
            }
            for (int li = 0; li < g.n_layers; ++li) {
                std::vector<char> seen((size_t) g.n_exp, 0);
                for (int e : prio[(size_t) li]) seen[(size_t) e] = 1;
                for (int e = 0; e < g.n_exp; ++e)
                    if (!seen[(size_t) e]) prio[(size_t) li].push_back(e);
            }
            if (np > 0) info.push_back("placement: priority.txt (" + std::to_string(np) + " layers)");
            // MAYA_ERGO_ONLY ("<layer> e,e,..."; layers not listed keep all): the masked experts are never routed to
            // (mask_router), so they are neither kept in VRAM nor pooled - the kept ones go first in each layer's order
            kept.assign((size_t) g.n_layers, std::vector<char>((size_t) g.n_exp, 1));
            n_kept.assign((size_t) g.n_layers, g.n_exp);
            if (!only_path.empty()) {
                const char* op = only_path.c_str();
                std::ifstream of(op);
                int nl = 0;
                size_t nk = 0;
                for (std::string line; std::getline(of, line);) {
                    std::istringstream is(line);
                    int li;
                    std::string lst;
                    if (!(is >> li >> lst) || li < 0 || li >= g.n_layers) continue;
                    std::vector<char>& k = kept[(size_t) li];
                    std::fill(k.begin(), k.end(), 0);
                    std::istringstream ls(lst);
                    for (std::string x; std::getline(ls, x, ',');) {
                        const int e = std::atoi(x.c_str());
                        if (e >= 0 && e < g.n_exp) k[(size_t) e] = 1;
                    }
                    std::vector<int>& pr = prio[(size_t) li];
                    std::stable_partition(pr.begin(), pr.end(), [&](int e) { return k[(size_t) e] != 0; });
                    n_kept[(size_t) li] = (int) std::count(k.begin(), k.end(), 1);
                    nk += (size_t) n_kept[(size_t) li];
                    ++nl;
                }
                info.push_back("expert mask: " + std::to_string(nk) + " experts routable in " + std::to_string(nl) +
                               " layers (" + only_path +
                               "; MAYA_ERGO_ONLY=off: no mask), the others neither in VRAM nor pooled");
            } else {
                info.push_back("expert mask: none - every expert routable (no pack expert-mask.txt, or MAYA_ERGO_ONLY=off)");
            }
        }
        xs.assign((size_t) g.n_layers * g.n_exp, XStat{});
        // the routed experts kept in VRAM while each GPU keeps reserve_gb free: round robin over its layers
        size_t res_total = 0, all_total = 0;
        for (Dev& d : D) {
            CK(cudaSetDevice(d.id));
            size_t fr = 0, tot = 0;
            CK(cudaMemGetInfo(&fr, &tot));
            const size_t reserve = (size_t) ((o.reserve_gb < 0 ? 1.0 : o.reserve_gb) * (1u << 30));
            size_t budget = fr > reserve ? fr - reserve : 0;
            std::vector<int> ml;
            for (int li : d.layers)
                if (L[(size_t) li].moe) ml.push_back(li);
            std::vector<int> nres(ml.size(), 0);
            const int cap = o.resident_cap < 0 ? g.n_exp : std::min(o.resident_cap, g.n_exp);
            for (bool grew = true; grew;) {
                grew = false;
                for (size_t i = 0; i < ml.size(); ++i) {
                    const Layer& l = L[(size_t) ml[i]];
                    if (nres[i] < std::min(cap, n_kept[(size_t) ml[i]]) && budget >= l.blob) {
                        budget -= l.blob;
                        ++nres[i];
                        grew = true;
                    }
                }
            }
            for (size_t i = 0; i < ml.size(); ++i) {
                Layer& l = L[(size_t) ml[i]];
                l.res_slot.assign((size_t) g.n_exp, -1);
                l.res_ids.clear();
                if (nres[i] > 0 && !dalloc(d.id, l.res_base, (size_t) nres[i] * l.blob, err)) return false;
                for (int sl = 0; sl < nres[i]; ++sl) {   // (the first nres of the layer's priority order)
                    const int e = prio[(size_t) ml[i]][(size_t) sl];
                    l.res_slot[(size_t) e] = sl;
                    l.res_ids.push_back(e);
                }
                st.resident += nres[i];
                res_total += (size_t) nres[i] * l.blob;
                all_total += (size_t) g.n_exp * l.blob;
            }
        }
        st.vram_gb = (double) res_total / (1u << 30);
        st.all_gb = (double) all_total / (1u << 30);
        open_load_files();
        // the resident blobs from the files: two pinned buffers in turn a GPU
        for (Dev& d : D) {
            CK(cudaSetDevice(d.id));
            size_t mx = 0;
            for (int li : d.layers) mx = std::max(mx, L[(size_t) li].blob);
            if (mx == 0) continue;
            uint8_t* pin[2] = {nullptr, nullptr};
            cudaEvent_t ev[2];
            for (int b = 0; b < 2; ++b) {
                CK(cudaMallocHost(&pin[b], mx));
                CK(cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming));
                CK(cudaEventRecord(ev[b], d.s));
            }
            int n = 0;
            for (int li : d.layers) {
                const Layer& l = L[(size_t) li];
                for (size_t s = 0; s < l.res_ids.size(); ++s, ++n) {
                    const int b = n & 1;
                    CK(cudaEventSynchronize(ev[b]));
                    load_copy(l, l.res_ids[s], pin[b]);
                    CK(cudaMemcpyAsync(l.res_base + s * l.blob, pin[b], l.blob, cudaMemcpyHostToDevice, d.s));
                    CK(cudaEventRecord(ev[b], d.s));
                }
            }
            CK(cudaStreamSynchronize(d.s));
            for (int b = 0; b < 2; ++b) {
                cudaFreeHost(pin[b]);
                cudaEventDestroy(ev[b]);
            }
        }
        // the pinned pool (as maya-mm3's): the experts not in VRAM assembled once in pinned RAM - a staging copy is then
        // one DMA - as many as the RAM this process can still get holds beside a headroom (a tenth of the RAM, 4-16 GB),
        // spread over the layers (rank r of every layer before rank r+1); the rest read from the model's mapped files.
        // A pool the OS will not pin whole is tried at three quarters of the size, down to an eighth.  --no-pin-pool: none
        if (o.pin_pool) {
            std::vector<std::pair<int, int>> cand;   // (layer, expert)
            std::vector<std::vector<int>> miss(L.size());
            size_t total = 0, most = 0;
            for (size_t li = 0; li < L.size(); ++li) {
                if (!L[li].moe) continue;
                for (int e : prio[li])   // (priority order: the pool takes the earlier ones first)
                    if (L[li].res_slot[(size_t) e] < 0 && kept[li][(size_t) e]) {
                        miss[li].push_back(e);
                        total += L[li].blob;
                    }
                most = std::max(most, miss[li].size());
            }
            for (size_t r = 0; r < most; ++r)
                for (size_t li = 0; li < L.size(); ++li)
                    if (r < miss[li].size()) cand.push_back({(int) li, miss[li][r]});
            const double tram = (double) os::ram_total();
            // headroom: a fifth of the RAM, 8-24 GB (a tenth, as maya-mm3, left the kernel too little beside a 78 GB
            // pool on 94 GB: the pool's page faults stalled on reclaim).  MAYA_ERGO_POOL_GB: the pool's size cap
            double head = tram > 0 ? std::min(24.0, std::max(8.0, tram / 5.0 / (1u << 30))) * (1u << 30)
                                   : 16.0 * (1u << 30);
            if (const char* hg = ::mm3::env("ERGO_HEAD_GB"))   // MAYA_ERGO_HEAD_GB: the headroom instead (at least 2 GB)
                head = std::max(2.0, std::atof(hg)) * (1u << 30);
            const double avail = (double) os::ram_avail();   // (the page cache counts: the mapped files can be read again)
            double budget = avail > 0 ? avail - head : (double) total;
            if (const char* pg = ::mm3::env("ERGO_POOL_GB"))
                budget = std::min(budget, std::atof(pg) * (1u << 30));
            size_t want = 0, nw = 0;
            for (; nw < cand.size(); ++nw) {
                const size_t b = L[(size_t) cand[nw].first].blob;
                if ((double) (want + b) > budget) break;
                want += b;
            }
            // pinned in chunks (MAYA_ERGO_POOL_CHUNK_GB, default 4): one pinned allocation is capped near the RAM of
            // one NUMA node (gpubox: ~65 of 96 GB), chunks are not - the kernel fills the first node, then the next;
            // the pool ends where a chunk is refused
            CK(cudaSetDevice(D[0].id));
            for (Layer& l : L)
                if (l.moe) l.host_blob.assign((size_t) g.n_exp, nullptr);
            const char* cg = ::mm3::env("ERGO_POOL_CHUNK_GB");
            const size_t chunk = (size_t) (std::max(0.25, cg != nullptr ? std::atof(cg) : 4.0) * (1u << 30));
            size_t got = 0, ng = 0;
            bool dropped = false;
            drop_file_pages();   // (the load's reads cached: the pool's pages come from free RAM)
            while (ng < nw) {
                size_t j = ng, bytes = 0;
                while (j < nw && (j == ng || bytes + L[(size_t) cand[j].first].blob <= chunk))
                    bytes += L[(size_t) cand[j++].first].blob;
                uint8_t* c = nullptr;
                if (cudaHostAlloc((void**) &c, bytes, cudaHostAllocPortable) != cudaSuccess) {
                    // pinning takes free pages, it does not reclaim the page cache: the model's pages let go, once
                    cudaGetLastError();
                    c = nullptr;
                    if (!dropped) {
                        drop_file_pages();
                        dropped = true;
                        if (cudaHostAlloc((void**) &c, bytes, cudaHostAllocPortable) != cudaSuccess) {
                            cudaGetLastError();
                            c = nullptr;
                        }
                    }
                    if (c == nullptr) break;
                }
                pool.push_back(c);
                for (size_t off = 0; ng < j; ++ng) {
                    Layer& l = L[(size_t) cand[ng].first];
                    l.host_blob[(size_t) cand[ng].second] = c + off;
                    off += l.blob;
                }
                got += bytes;
            }
            nw = ng;
            want = got;
            if (want == 0 || pool.empty()) {
                for (Layer& l : L) l.host_blob.clear();
                if (total > 0)
                    info.push_back("pinned pool: none - " + std::to_string(total >> 30) + " GB of experts outside VRAM, " +
                                   std::to_string((long long) std::max(0.0, budget / (1u << 30))) +
                                   " GB of RAM to spare: staged from the model's files");
            } else {
                const double tp = now();
                std::atomic<size_t> next{0};
                std::vector<std::thread> th;
                const unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
                for (unsigned t = 0; t < nt; ++t)
                    th.emplace_back([&] {
                        for (size_t i; (i = next.fetch_add(1)) < nw;) {
                            const Layer& l = L[(size_t) cand[i].first];
                            load_copy(l, cand[i].second, l.host_blob[(size_t) cand[i].second]);
                        }
                    });
                for (auto& t : th) t.join();
                st.pinned_gb = (double) want / (1u << 30);
                st.pooled = (long) nw;
                info.push_back("pinned pool: " + std::to_string(nw) + " of the " + std::to_string(cand.size()) +
                               " experts outside VRAM (" + std::to_string(want >> 30) + " of " +
                               std::to_string(total >> 30) + " GB in " + std::to_string(pool.size()) + " chunks, " +
                               std::to_string((int) (now() - tp)) +
                               " s; RAM available " + std::to_string((long long) (avail / (1u << 30))) + " GB, headroom " +
                               std::to_string((long long) (head / (1u << 30))) + " GB)" +
                               (nw < cand.size() ? ", the rest from the model's files" : ""));
            }
        }
        if (const char* ce = ::mm3::env("ERGO_CPU"); ce != nullptr && std::atoi(ce) != 0) {
            if (pool.empty()) {
                info.push_back("NOTE: MAYA_ERGO_CPU: no pinned pool - the CPU lane is off");
            } else {
                bool ok = true;
                cfmt.assign(L.size(), {});
                for (size_t li = 0; li < L.size() && ok; ++li) {
                    if (!L[li].moe) continue;
                    std::string e2;
                    if (!cpu_fmt(L[li], cfmt[li], e2)) {
                        info.push_back("NOTE: MAYA_ERGO_CPU: layer " + std::to_string(li) + ": " + e2 +
                                       " - the CPU lane is off");
                        ok = false;
                    }
                }
                if (ok) {
                    const char* mt = ::mm3::env("ERGO_CPU_MAX_T");
                    cpu_max_t = std::max(1, mt != nullptr ? std::atoi(mt) : 4);
                    const char* pe = ::mm3::env("ERGO_CPU_PIN");
                    const bool pin_on = pe == nullptr || std::atoi(pe) != 0;
                    lane = std::make_unique<ErgoPool>(cpu_thr > 0 ? cpu_thr : 0, pin_on);
                    const int rows = std::max(cpu_max_t, o.fast_decode ? kWinMax : 1);
                    CK(cudaMallocHost(&cpu_x, (size_t) rows * g.dim * sizeof(float)));
                    CK(cudaMallocHost(&cpu_y, (size_t) rows * g.k_exp * g.dim * sizeof(float)));
                    info.push_back("CPU lane: the pooled experts of a forward of at most " + std::to_string(cpu_max_t) +
                                   " tokens on " + std::to_string(lane->threads()) + " threads, " +
                                   (lane->pinned() ? "one a physical core (pinned)" : "unpinned") + " (MAYA_ERGO_CPU)");
                }
            }
        }
        // (the files stay open: stage() reads the experts outside VRAM and the pool with pread)
        // peer access where the GPUs have it (the forward's hops)
        for (Dev& a : D)
            for (Dev& b : D) {
                if (&a == &b) continue;
                int can = 0;
                if (cudaDeviceCanAccessPeer(&can, a.id, b.id) == cudaSuccess && can) {
                    cudaSetDevice(a.id);
                    cudaDeviceEnablePeerAccess(b.id, 0);
                }
                cudaGetLastError();
            }
        for (Dev& d : D) {
            CK(cudaSetDevice(d.id));
            CK(cudaDeviceSynchronize());
            size_t fr = 0, tot = 0;
            CK(cudaMemGetInfo(&fr, &tot));
            int nr = 0;
            for (int li : d.layers) nr += (int) L[(size_t) li].res_ids.size();
            if (!d.layers.empty())
                info.push_back("CUDA" + std::to_string(d.id) + ": layers " + std::to_string(d.layers.front()) + "-" +
                               std::to_string(d.layers.back()) + ", " + std::to_string(nr) + " experts resident, " +
                               std::to_string(d.n_slots) + " staging slots, " + std::to_string(fr >> 20) + " MB free");
            char b[400];
            std::snprintf(b, sizeof b,
                          "VRAM dev=%d pci=- total=%zu free=%zu weights=0 kv=0 kv_ram=0 act=0 drafter=0 window=0 pool=0 "
                          "tail=0 borrow=0 vision=0 vision_own=0 prompt=0 tp=0 tp_n=1 slots=%d ctx=%d layers=%d-%d",
                          d.id, tot, fr, d.n_slots + nr, o.max_ctx, d.layers.empty() ? 0 : d.layers.front(),
                          d.layers.empty() ? -1 : d.layers.back());
            vram.push_back(b);
        }
        info.push_back("experts: " + std::to_string(st.resident) + " of " +
                       std::to_string(g.n_exp * (int) std::count(g.moe.begin(), g.moe.end(), 1)) + " in VRAM (" +
                       std::to_string((int) st.vram_gb) + " of " + std::to_string((int) st.all_gb) +
                       " GB), the rest staged (pinned pool, else the model's files)");
        info.push_back("KV cache: BF16, " + std::to_string(kvpos * g.n_layers / 1024) + " KB a position, context " +
                       std::to_string(o.max_ctx));
        st.load_s = now() - t0;
        return true;
    }

    // y = x W for T rows: the GEMV (F32 x) for a few rows, else the prompt path's GEMM (FP16 x)
    bool matmul(const x3::Mat& m, const float* xf, const uint16_t* x16, int T, float* y, Dev& d, std::string& err,
                bool same_x = false) {
        // MAYA_ERGO_GV: a Q8_0 matrix (fmt 4, ggml type 8) on ergo_gv; same_x - the caller's xf unchanged since the
        // matmul before, whose quantized activations are reused when they are this xf's
        if (gv_on && d.gxq != nullptr && T <= ergo::gv::kMaxCols && m.fmt == 4 && m.gg_type == 8 && m.k % 256 == 0 &&
            m.k <= kGvMaxK) {
            const size_t rb = m.ld != 0 ? (size_t) m.ld : (size_t) m.k / 32 * 34;
            const bool have = same_x && d.gx_src == xf && d.gx_t == T && d.gx_k == m.k;
            if (!have) ergo::gv::q8_act(xf, (size_t) m.k, T, m.k, d.gxq, d.gxd, d.s);
            d.gx_src = xf;
            d.gx_t = T;
            d.gx_k = m.k;
            if (ergo::gv::gemv_raw(static_cast<const uint8_t*>(m.raw), rb, m.n, m.k, d.gxq, d.gxd, T, y, (size_t) m.n,
                                   d.s)) {
                ++gv_calls;
                return true;
            }
        }
        if (T <= kMvRows && m.k <= kMvMaxK) {
            const int cols = std::max(1, x3::mv_cols(m));
            for (int c0 = 0; c0 < T; c0 += cols) {
                x3::MvJob j;
                j.m = &m;
                j.xf = xf + (size_t) c0 * m.k;
                j.y = y + (size_t) c0 * m.n;
                j.ncol = std::min(cols, T - c0);
                j.xf_cs = (size_t) m.k;
                j.y_cs = (size_t) m.n;
                if (!x3::mv(&j, 1, d.s)) {
                    err = "mv";
                    return false;
                }
            }
            return true;
        }
        x3::gemm_rows(m, x16, m.k, T, y, m.n, 0.0f, d.s);
        return true;
    }

    bool stage(const Layer& l, Dev& d, int e, int s, std::string& err) {
        const int li = (int) (&l - L.data());
        if (!l.host_blob.empty() && l.host_blob[(size_t) e] != nullptr) {   // from the pinned pool: one DMA
            CK(cudaMemcpyAsync(d.stg + (size_t) s * d.slot_bytes, l.host_blob[(size_t) e], l.blob,
                               cudaMemcpyHostToDevice, d.s));
            ++st.staged;
            ++xstat(li, e).pool;
            xstat(li, e).pool_mb += (double) l.blob / 1e6;
            return true;
        }
        CK(cudaStreamSynchronize(d.s));   // (the pinned blob is free)
        const double tf = now();
        {
            const Src& sr = l.src[(size_t) e];
            if (lfd.empty() || !pread_all(sr.fu, sr.ou, d.pin, l.up_bytes, false) ||
                !pread_all(sr.fd, sr.od, d.pin + l.lay.trellis[2], l.down_bytes, false))
                assemble(l, e, d.pin);
        }
        ++xstat(li, e).file;
        xstat(li, e).file_ms += (now() - tf) * 1e3;
        CK(cudaMemcpyAsync(d.stg + (size_t) s * d.slot_bytes, d.pin, l.blob, cudaMemcpyHostToDevice, d.s));
        ++st.staged;
        return true;
    }

    // the routed experts of layer l for this chunk (maya-mm3's experts(): a pass over the resident ones, then one a
    // batch of staging slots) -> y rows (sorted by expert), invrow
    bool experts(Layer& l, Dev& d, int T, const std::vector<int>& top, std::string& err) {
        const int K = g.k_exp;
        std::vector<std::vector<int>> rows_of((size_t) g.n_exp);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < K; ++i) rows_of[(size_t) top[(size_t) t * K + i]].push_back(t * K + i);
        std::vector<int> staged;
        for (int e = 0; e < g.n_exp; ++e)
            if (!rows_of[(size_t) e].empty() && l.res_slot[(size_t) e] < 0) staged.push_back(e);
        std::vector<int> cpu_ex;   // (the pooled ones of a short forward, MAYA_ERGO_CPU)
        if (lane && T <= cpu_max_t && !l.host_blob.empty()) {
            std::vector<int> rest;
            for (int e : staged) (l.host_blob[(size_t) e] != nullptr ? cpu_ex : rest).push_back(e);
            staged.swap(rest);
        }
        struct Pass {
            const uint8_t* wbase;
            size_t stride;
            std::vector<int> slot_expert;
            int row0 = 0, rows = 0, max_rows = 0;
            std::vector<int> bounds;
            bool staged = false;
            bool cpu = false;   // (MAYA_ERGO_CPU: the CPU lane's experts, rows filled from the host)
        };
        std::vector<Pass> passes;
        if (!l.res_ids.empty()) passes.push_back({l.res_base, l.blob, l.res_ids});
        const long long lid = (long long) (&l - L.data());
        for (size_t si = 0; si < staged.size();) {
            std::vector<int> se((size_t) d.n_slots, -1), fresh;
            for (int n = 0; si < staged.size() && n < d.n_slots; ++si, ++n) {
                const int e = staged[si];
                int at = -1;
                for (int s = 0; s < d.n_slots; ++s)
                    if (d.slot_owner[(size_t) s] == lid * 1024 + e) at = s;
                if (at >= 0 && se[(size_t) at] < 0) se[(size_t) at] = e;
                else fresh.push_back(e);
            }
            for (int e : fresh) {
                int best = -1;
                for (int s = 0; s < d.n_slots; ++s)
                    if (se[(size_t) s] < 0 && (best < 0 || d.slot_used[(size_t) s] < d.slot_used[(size_t) best])) best = s;
                se[(size_t) best] = e;   // (a batch is at most n_slots experts: a free slot is always there)
            }
            Pass p{d.stg, d.slot_bytes, std::move(se)};
            p.staged = true;
            passes.push_back(std::move(p));
        }
        if (!cpu_ex.empty()) {
            Pass p{nullptr, 0, cpu_ex};
            p.cpu = true;
            passes.push_back(std::move(p));
        }
        std::vector<int> rowidx, invrow((size_t) T * K, -1);
        rowidx.reserve((size_t) T * K);
        for (Pass& p : passes) {
            p.row0 = (int) rowidx.size();
            for (int e : p.slot_expert) {
                p.bounds.push_back((int) rowidx.size());
                if (e < 0) continue;
                for (int ent : rows_of[(size_t) e]) {
                    invrow[(size_t) ent] = (int) rowidx.size();
                    rowidx.push_back(ent / K);
                }
                p.max_rows = std::max(p.max_rows, (int) rows_of[(size_t) e].size());
            }
            p.bounds.push_back((int) rowidx.size());
            p.rows = (int) rowidx.size() - p.row0;
        }
        if ((int) rowidx.size() != T * K) {
            err = "internal: routed rows " + std::to_string(rowidx.size());
            return false;
        }
        CK(cudaMemcpyAsync(d.rowidx, rowidx.data(), rowidx.size() * 4, cudaMemcpyHostToDevice, d.s));
        CK(cudaMemcpyAsync(d.invrow, invrow.data(), invrow.size() * 4, cudaMemcpyHostToDevice, d.s));
        // the CPU lane's experts while the GPU runs the passes: x to the host, then their rows into cpu_y
        std::future<void> cf;
        const Pass* cpp = nullptr;
        for (const Pass& p : passes)
            if (p.cpu && p.rows > 0) cpp = &p;
        if (cpp != nullptr) {
            CK(cudaMemcpyAsync(cpu_x, d.xn, (size_t) T * g.dim * sizeof(float), cudaMemcpyDeviceToHost, d.s));
            CK(cudaStreamSynchronize(d.s));
            for (int e : cpp->slot_expert) ++xstat(lid, e).cpu;
            cf = std::async(std::launch::async, [&, cpp] { cpu_rows(l, *cpp, rows_of, invrow, K); });
        }
        for (const Pass& p : passes) {
            if (p.rows == 0 || p.cpu) continue;
            if (p.staged) {
                for (int s = 0; s < d.n_slots; ++s) {
                    const int e = p.slot_expert[(size_t) s];
                    if (e < 0) continue;
                    if (d.slot_owner[(size_t) s] != lid * 1024 + e) {
                        if (!stage(l, d, e, s, err)) return false;
                        d.slot_owner[(size_t) s] = lid * 1024 + e;
                    } else
                        ++xstat(lid, e).slot;
                    d.slot_used[(size_t) s] = fwd;
                }
            }
            CK(cudaMemcpyAsync(d.bounds, p.bounds.data(), p.bounds.size() * 4, cudaMemcpyHostToDevice, d.s));
            x3::SetArgs sa;
            sa.wbase = p.wbase;
            sa.stride = p.stride;
            sa.lay = l.lay;
            sa.n_exp = (int) p.slot_expert.size();
            sa.bounds = d.bounds;
            sa.row0 = p.row0;
            sa.max_rows = p.max_rows;
            sa.n_embd = g.dim;
            sa.n_ff = g.ff;
            sa.limit = -1.0f;   // (ds4_iq.cu: relu(g) relu(u) - the gate role reads up: relu(u)^2)
            sa.hbounds = p.bounds.data();
            sa.x16 = d.xn16;
            sa.graw = d.y + (size_t) p.row0 * g.dim;
            x3::set_gate_up(sa, d.xn, g.dim, d.rowidx + p.row0, d.h16, g.ff, d.s);
            x3::set_down(sa, d.h16, g.ff, d.y + (size_t) p.row0 * g.dim, g.dim, d.s);
            CK(cudaStreamSynchronize(d.s));   // (the next pass rewrites the bounds and h16)
        }
        if (cf.valid()) {
            cf.get();
            CK(cudaMemcpyAsync(d.y + (size_t) cpp->row0 * g.dim, cpu_y, (size_t) cpp->rows * g.dim * sizeof(float),
                               cudaMemcpyHostToDevice, d.s));
            CK(cudaStreamSynchronize(d.s));   // (cpu_y is the next layer's)
        }
        return true;
    }

    // the CPU lane's rows of a CPU pass: each (expert, token) entry's relu^2(x Wup) Wdown (the raw rows the GPU passes
    // write; expert_norm and the weights follow on the GPU) into cpu_y at its row - x from cpu_x, the weights from the
    // pinned pool (up at 0, down at the layout's trellis[2])
    template <class PassT>
    void cpu_rows(const Layer& l, const PassT& p, const std::vector<std::vector<int>>& rows_of,
                  const std::vector<int>& invrow, int K) {
        namespace dg = maya::ds4::gguf;
        constexpr int kRows = 64, kMaxN = 8;
        const dg::IqCpu& f = cfmt[(size_t) (&l - L.data())];
        const int dim = g.dim, ff = g.ff;
        struct Ent {
            int e, t, row;
        };
        struct Chunk {
            int e, j0, n;
        };
        std::vector<Ent> ent;
        std::vector<Chunk> ch;
        std::vector<char> used;
        for (int e : p.slot_expert) {
            if (e < 0) continue;
            const std::vector<int>& rs = rows_of[(size_t) e];
            for (size_t a = 0; a < rs.size(); a += kMaxN) {
                const int n = (int) std::min<size_t>(kMaxN, rs.size() - a);
                ch.push_back({e, (int) ent.size(), n});
                for (int i = 0; i < n; ++i) {
                    const int en = rs[a + (size_t) i];
                    ent.push_back({e, en / K, invrow[(size_t) en] - p.row0});
                }
            }
        }
        const int N = (int) ent.size(), C = (int) ch.size();
        if (N == 0) return;
        int T = 0;
        for (const Ent& x : ent) T = std::max(T, x.t + 1);
        std::vector<uint8_t> xq((size_t) T * f.act_bytes), hq((size_t) N * f.h_bytes);
        std::vector<float> u((size_t) N * ff);
        used.assign((size_t) T, 0);
        for (const Ent& x : ent) used[(size_t) x.t] = 1;
        lane->parallel_for(T, [&](int t) {
            if (used[(size_t) t]) dg::iq_cpu_quant(f.gu_act, cpu_x + (size_t) t * dim, dim, xq.data() + (size_t) t * f.act_bytes);
        });
        const int GB = (ff + kRows - 1) / kRows, DB = (dim + kRows - 1) / kRows;
        lane->parallel_for(C * GB, [&](int j) {
            const Chunk& c = ch[(size_t) (j / GB)];
            const int b = j % GB;
            const void* ap[kMaxN];
            float* op[kMaxN];
            for (int i = 0; i < c.n; ++i) {
                const Ent& x = ent[(size_t) (c.j0 + i)];
                ap[i] = xq.data() + (size_t) x.t * f.act_bytes;
                op[i] = u.data() + (size_t) (c.j0 + i) * ff;
            }
            dg::iq_cpu_rows(l.lay.gg_type[1], l.host_blob[(size_t) c.e], f.gu_row, dim, ap, c.n, op, b * kRows,
                            std::min(ff, (b + 1) * kRows));
        });
        lane->parallel_for(N, [&](int j) {
            float* h = u.data() + (size_t) j * ff;
            for (int i = 0; i < ff; ++i) {
                const float r = h[i] > 0.0f ? h[i] : 0.0f;
                h[i] = r * r;
            }
            dg::iq_cpu_quant(f.d_act, h, ff, hq.data() + (size_t) j * f.h_bytes);
        });
        lane->parallel_for(C * DB, [&](int j) {
            const Chunk& c = ch[(size_t) (j / DB)];
            const int b = j % DB;
            const void* hp[kMaxN];
            float* op[kMaxN];
            for (int i = 0; i < c.n; ++i) {
                const Ent& x = ent[(size_t) (c.j0 + i)];
                hp[i] = hq.data() + (size_t) (c.j0 + i) * f.h_bytes;
                op[i] = cpu_y + (size_t) x.row * dim;
            }
            dg::iq_cpu_rows(l.lay.gg_type[2], l.host_blob[(size_t) c.e] + l.lay.trellis[2], f.d_row, ff, hp, c.n, op,
                            b * kRows, std::min(dim, (b + 1) * kRows));
        });
    }

    // the fast decode's MoE block of one token (d.xn: the FFN input; -> d.ao): the router on the side stream while the
    // shared expert runs, one wait for its 8 picks; the plan - resident blobs in VRAM, the others staged into slots,
    // or (MAYA_ERGO_CPU) the pooled ones on the CPU lane - and the 8 raw rows on the decode kernels (mm3_gguf's
    // moe_rows, the CPU's rows copied in), then expert_norm and moe_combine as the prompt path
    // the fast decode's MoE block of a window (2..kWinMax tokens: a prompt lookup's verify): as moe_token, the routing
    // of all T tokens in one wait; each distinct expert's tokens one group - resident blobs in place, staged ones in
    // slots, (MAYA_ERGO_CPU) pooled ones on the CPU lane - through mm3_gguf's win_rows (each expert read once for its
    // tokens); entry t * 8 + i's raw row at d.y row t * 8 + i, then expert_norm and moe_combine.  false with err
    // empty: more staged experts than slots (the caller takes the prompt path)
    bool moe_window(Layer& l, Dev& d, int li, int T, std::string& err) {
        const int K = g.k_exp, E = T * K;
        if (K != 8) return false;
        CK(cudaEventRecord(d.ev_x, d.s));
        CK(cudaStreamWaitEvent(d.s2, d.ev_x, 0));
        k::rows_dot(l.gate, g.n_exp, g.dim, d.xn, T, d.logit, d.s2);
        k::route(d.logit, l.bias, T, g.n_exp, K, d.top, d.w, d.s2);
        CK(cudaMemcpyAsync(d.top_h, d.top, (size_t) E * 4, cudaMemcpyDeviceToHost, d.s2));
        CK(cudaMemcpyAsync(d.w_h, d.w, (size_t) E * 4, cudaMemcpyDeviceToHost, d.s2));
        const bool want_cpu = lane && !l.host_blob.empty();
        if (want_cpu) CK(cudaMemcpyAsync(cpu_x, d.xn, (size_t) T * g.dim * 4, cudaMemcpyDeviceToHost, d.s2));
        if (!matmul(l.su, d.xn, d.xn16, T, d.g, d, err)) return false;
        ek::relu2(d.g, (size_t) T * g.ff_shared, d.g, d.h16, d.s);
        if (!matmul(l.sd, d.g, d.h16, T, d.sh, d, err)) return false;
        k::rms(d.sh, l.psn, T, g.dim, g.eps, d.sh, nullptr, d.s);
        gmark(li, 2, d.s);
        const double ts = now();
        CK(cudaStreamSynchronize(d.s2));
        st.t_sync += now() - ts;
        const int* top = d.top_h;
        const float* wh = d.w_h;
        for (int i = 0; i < E; ++i)
            if (top[i] < 0 || top[i] >= g.n_exp) {
                err = "layer " + std::to_string(li) + ": routed to expert " + std::to_string(top[i]) + " (non-finite router?)";
                return false;
            }
        // the groups: the entries by expert
        std::vector<std::pair<int, int>> pe((size_t) E);
        for (int i = 0; i < E; ++i) pe[(size_t) i] = {top[i], i};
        std::sort(pe.begin(), pe.end());
        struct Grp {
            int e, a, b;   // entries pe[a..b)
        };
        std::vector<Grp> gpu, cpu, stg;
        for (int a = 0; a < E;) {
            int b = a;
            while (b < E && pe[(size_t) b].first == pe[(size_t) a].first) ++b;
            const int e = pe[(size_t) a].first;
            if (l.res_slot[(size_t) e] >= 0) gpu.push_back({e, a, b});
            else if (want_cpu && l.host_blob[(size_t) e] != nullptr) cpu.push_back({e, a, b});
            else stg.push_back({e, a, b});
            a = b;
        }
        if ((int) stg.size() > std::min(d.n_slots, 64)) {
            ++win_fallback;
            return false;   // (err empty: the prompt path)
        }
        st.profiled += E;
        const long long lid = li;
        for (int t = 0; t < T; ++t) {   // (the stats: rank by weight within the token's picks)
            int ord[8];
            for (int i = 0; i < K; ++i) ord[i] = i;
            std::sort(ord, ord + K, [&](int a, int b) { return wh[t * K + a] > wh[t * K + b]; });
            for (int r = 0; r < K; ++r) {
                const int e = top[t * K + ord[r]];
                XStat& x = xstat(li, e);
                ++x.rank[r];
                x.wsum += wh[t * K + ord[r]];
                if (l.res_slot[(size_t) e] >= 0) ++x.vram;
            }
        }
        // staged experts into slots (an expert already in one keeps it)
        char busy[64] = {0};
        for (const Grp& gr : stg) {
            const int e = gr.e;
            int at = -1;
            for (int sl = 0; sl < d.n_slots && sl < 64; ++sl)
                if (d.slot_owner[(size_t) sl] == lid * 1024 + e && !busy[sl]) at = sl;
            if (at >= 0) {
                ++xstat(lid, e).slot;
            } else {
                for (int sl = 0; sl < d.n_slots && sl < 64; ++sl)
                    if (!busy[sl] && (at < 0 || d.slot_used[(size_t) sl] < d.slot_used[(size_t) at])) at = sl;
                if (!stage(l, d, e, at, err)) return false;
                d.slot_owner[(size_t) at] = lid * 1024 + e;
            }
            busy[at] = 1;
            d.slot_used[(size_t) at] = fwd;
            gpu.push_back({e, gr.a, gr.b});
            gpu.back().e = -1 - at;   // (a slot: -1 - slot)
        }
        // the device groups
        unsigned long long* gp = (unsigned long long*) d.win_h;
        int* gs = (int*) (d.win_h + kWinEnt * 8);
        int* ge = gs + kWinEnt + 1;
        int* gn = ge + kWinEnt;
        int ng = 0, ne = 0;
        for (const Grp& gr : gpu) {
            gp[ng] = gr.e >= 0 ? (unsigned long long) (l.res_base + (size_t) l.res_slot[(size_t) gr.e] * l.blob)
                               : (unsigned long long) (d.stg + (size_t) (-1 - gr.e) * d.slot_bytes);
            gs[ng] = ne;
            for (int j = gr.a; j < gr.b; ++j) ge[ne++] = pe[(size_t) j].second;
            ++ng;
        }
        gs[ng] = ne;
        *gn = ng;
        if (ng > 0) {
            CK(cudaMemcpyAsync(d.win_d, d.win_h, kWinBytes, cudaMemcpyHostToDevice, d.s));
            x3::WinArgs a;
            a.grp_ptr = (const unsigned long long*) d.win_d;
            a.grp_start = (const int*) (d.win_d + kWinEnt * 8);
            a.grp_ent = a.grp_start + kWinEnt + 1;
            a.n_groups = a.grp_ent + kWinEnt;
            a.x = d.xn;
            a.x_stride = (size_t) g.dim;
            a.h = d.wh;
            a.part = d.y;
            a.lay = l.lay;
            a.T = T;
            a.k = K;
            a.n_embd = g.dim;
            a.n_ff = g.ff;
            a.limit = -1.0f;   // (relu(u)^2)
            if (!gg::win_rows(a, d.s)) {
                err = "win_rows";
                return false;
            }
        }
        gmark(li, 3, d.s);
        if (!cpu.empty()) {   // the CPU lane's rows while the GPU runs the others'
            const double tl = now();
            std::vector<std::pair<int, std::vector<int>>> cg;
            for (const Grp& gr : cpu) {
                std::vector<int> en;
                for (int j = gr.a; j < gr.b; ++j) en.push_back(pe[(size_t) j].second);
                cg.push_back({gr.e, std::move(en)});
                ++xstat(lid, gr.e).cpu;
            }
            cpu_win(l, cg);
            st.t_lane += now() - tl;
            for (const auto& [e, en] : cg) {
                st.cpu_experts += (long) en.size();
                for (int ent : en)
                    CK(cudaMemcpyAsync(d.y + (size_t) ent * g.dim, cpu_y + (size_t) ent * g.dim, (size_t) g.dim * 4,
                                       cudaMemcpyHostToDevice, d.s));
            }
        }
        ek::expert_norm(d.y, d.inv_id, d.top, l.pen, T, K, g.dim, g.eps, d.s);
        k::moe_combine(nullptr, d.y, d.inv_id, d.w, d.sh, T, K, g.dim, g.scale, d.ao, d.s);
        ++win_layers;
        return true;
    }

    // the CPU lane's rows of a window's pooled experts: for each (expert, its entries), relu^2(x_t Wup) Wdown into
    // cpu_y row ent (t = ent / 8, x_t from cpu_x) - up to 8 tokens a weight pass
    void cpu_win(const Layer& l, const std::vector<std::pair<int, std::vector<int>>>& cg) {
        namespace dg = maya::ds4::gguf;
        constexpr int kRows = 64, kMaxN = 8;
        const dg::IqCpu& f = cfmt[(size_t) (&l - L.data())];
        const int dim = g.dim, ff = g.ff, K = g.k_exp;
        struct Ch {
            int e;
            std::vector<int> ent;
            int j0;   // (index of its first entry in the flat lists)
        };
        std::vector<Ch> ch;
        int N = 0, T = 0;
        for (const auto& [e, en] : cg)
            for (size_t a = 0; a < en.size(); a += kMaxN) {
                Ch c{e, std::vector<int>(en.begin() + (long) a, en.begin() + (long) std::min(en.size(), a + kMaxN)), N};
                N += (int) c.ent.size();
                for (int x : c.ent) T = std::max(T, x / K + 1);
                ch.push_back(std::move(c));
            }
        std::vector<uint8_t> xq((size_t) T * f.act_bytes), hq((size_t) N * f.h_bytes);
        std::vector<float> u((size_t) N * ff);
        std::vector<char> used((size_t) T, 0);
        for (const Ch& c : ch)
            for (int x : c.ent) used[(size_t) (x / K)] = 1;
        lane->parallel_for(T, [&](int t) {
            if (used[(size_t) t]) dg::iq_cpu_quant(f.gu_act, cpu_x + (size_t) t * dim, dim, xq.data() + (size_t) t * f.act_bytes);
        });
        const int C = (int) ch.size(), GB = (ff + kRows - 1) / kRows, DB = (dim + kRows - 1) / kRows;
        lane->parallel_for(C * GB, [&](int j) {
            const Ch& c = ch[(size_t) (j / GB)];
            const int b = j % GB, n = (int) c.ent.size();
            const void* ap[kMaxN];
            float* op[kMaxN];
            for (int i = 0; i < n; ++i) {
                ap[i] = xq.data() + (size_t) (c.ent[(size_t) i] / K) * f.act_bytes;
                op[i] = u.data() + (size_t) (c.j0 + i) * ff;
            }
            dg::iq_cpu_rows(l.lay.gg_type[1], l.host_blob[(size_t) c.e], f.gu_row, dim, ap, n, op, b * kRows,
                            std::min(ff, (b + 1) * kRows));
        });
        lane->parallel_for(N, [&](int j) {
            float* h = u.data() + (size_t) j * ff;
            for (int i = 0; i < ff; ++i) {
                const float r = h[i] > 0.0f ? h[i] : 0.0f;
                h[i] = r * r;
            }
            dg::iq_cpu_quant(f.d_act, h, ff, hq.data() + (size_t) j * f.h_bytes);
        });
        lane->parallel_for(C * DB, [&](int j) {
            const Ch& c = ch[(size_t) (j / DB)];
            const int b = j % DB, n = (int) c.ent.size();
            const void* hp[kMaxN];
            float* op[kMaxN];
            for (int i = 0; i < n; ++i) {
                hp[i] = hq.data() + (size_t) (c.j0 + i) * f.h_bytes;
                op[i] = cpu_y + (size_t) c.ent[(size_t) i] * dim;
            }
            dg::iq_cpu_rows(l.lay.gg_type[2], l.host_blob[(size_t) c.e] + l.lay.trellis[2], f.d_row, ff, hp, n, op,
                            b * kRows, std::min(dim, (b + 1) * kRows));
        });
    }

    bool moe_token(Layer& l, Dev& d, int li, std::string& err) {
        const int K = g.k_exp;
        CK(cudaEventRecord(d.ev_x, d.s));
        CK(cudaStreamWaitEvent(d.s2, d.ev_x, 0));
        k::rows_dot(l.gate, g.n_exp, g.dim, d.xn, 1, d.logit, d.s2);
        k::route(d.logit, l.bias, 1, g.n_exp, K, d.top, d.w, d.s2);
        CK(cudaMemcpyAsync(d.top_h, d.top, (size_t) K * 4, cudaMemcpyDeviceToHost, d.s2));
        CK(cudaMemcpyAsync(d.w_h, d.w, (size_t) K * 4, cudaMemcpyDeviceToHost, d.s2));
        const bool want_cpu = lane && cpu_max_t >= 1 && !l.host_blob.empty();
        if (want_cpu) CK(cudaMemcpyAsync(cpu_x, d.xn, (size_t) g.dim * 4, cudaMemcpyDeviceToHost, d.s2));
        // the shared expert into sh, its own norm (the main stream, meanwhile)
        std::string e2;
        if (!matmul(l.su, d.xn, d.xn16, 1, d.g, d, e2)) {
            err = e2;
            return false;
        }
        ek::relu2(d.g, (size_t) g.ff_shared, d.g, d.h16, d.s);
        if (!matmul(l.sd, d.g, d.h16, 1, d.sh, d, err)) return false;
        k::rms(d.sh, l.psn, 1, g.dim, g.eps, d.sh, nullptr, d.s);
        gmark(li, 2, d.s);
        const double ts = now();
        CK(cudaStreamSynchronize(d.s2));
        st.t_sync += now() - ts;
        int top[8];
        float wh[8];
        std::memcpy(top, d.top_h, (size_t) K * 4);
        std::memcpy(wh, d.w_h, (size_t) K * 4);
        for (int i = 0; i < K; ++i)
            if (top[i] < 0 || top[i] >= g.n_exp) {
                err = "layer " + std::to_string(li) + ": routed to expert " + std::to_string(top[i]) + " (non-finite router?)";
                return false;
            }
        st.profiled += K;
        {   // (the stats: rank by weight)
            int ord[8];
            for (int i = 0; i < K; ++i) ord[i] = i;
            std::sort(ord, ord + K, [&](int a, int b) { return wh[a] > wh[b]; });
            for (int r = 0; r < K; ++r) {
                const int e = top[ord[r]];
                XStat& x = xstat(li, e);
                ++x.rank[r];
                x.wsum += wh[ord[r]];
                if (l.res_slot[(size_t) e] >= 0) ++x.vram;
            }
        }
        // the plan
        const long long lid = li;
        unsigned long long* ph = d.plan_h;
        std::vector<int> cpu_i;
        char busy[64] = {0};
        for (int i = 0; i < K; ++i) {
            const int e = top[i];
            if (l.res_slot[(size_t) e] >= 0) {
                ph[i] = (unsigned long long) (l.res_base + (size_t) l.res_slot[(size_t) e] * l.blob);
                continue;
            }
            if (want_cpu && l.host_blob[(size_t) e] != nullptr) {
                ph[i] = 0;
                cpu_i.push_back(i);
                ++xstat(lid, e).cpu;
                continue;
            }
            int at = -1;
            for (int sl = 0; sl < d.n_slots; ++sl)
                if (d.slot_owner[(size_t) sl] == lid * 1024 + e && !(sl < 64 && busy[sl])) at = sl;
            if (at >= 0) {
                ++xstat(lid, e).slot;
            } else {
                for (int sl = 0; sl < d.n_slots && sl < 64; ++sl)
                    if (!busy[sl] && (at < 0 || d.slot_used[(size_t) sl] < d.slot_used[(size_t) at])) at = sl;
                if (!stage(l, d, e, at, err)) return false;
                d.slot_owner[(size_t) at] = lid * 1024 + e;
            }
            if (at < 64) busy[at] = 1;
            d.slot_used[(size_t) at] = fwd;
            ph[i] = (unsigned long long) (d.stg + (size_t) at * d.slot_bytes);
        }
        CK(cudaMemcpyAsync(d.plan_d, ph, (size_t) K * sizeof(unsigned long long), cudaMemcpyHostToDevice, d.s));
        x3::MoeArgs a;
        a.plan_ptr = d.plan_d;
        a.lay = l.lay;
        a.k = K;
        a.n_embd = g.dim;
        a.n_ff = g.ff;
        a.limit = -1.0f;   // (relu(u)^2: the gate role reads up)
        gg::moe_rows(a, d.xn, d.y, d.s);
        gmark(li, 3, d.s);
        if (!cpu_i.empty()) {   // the CPU lane's rows while the GPU runs the others'
            const double tl = now();
            cpu_token(l, top, cpu_i);
            st.t_lane += now() - tl;
            st.cpu_experts += (long) cpu_i.size();
            for (int i : cpu_i)
                CK(cudaMemcpyAsync(d.y + (size_t) i * g.dim, cpu_y + (size_t) i * g.dim, (size_t) g.dim * 4,
                                   cudaMemcpyHostToDevice, d.s));
            // (cpu_y is rewritten by the next MoE layer's CPU rows only after its routing wait, which follows this
            //  layer's copies on the main stream)
        }
        ek::expert_norm(d.y, d.inv_id, d.top, l.pen, 1, K, g.dim, g.eps, d.s);
        k::moe_combine(nullptr, d.y, d.inv_id, d.w, d.sh, 1, K, g.dim, g.scale, d.ao, d.s);
        ++fast_tok_layers;
        return true;
    }

    // the CPU lane's rows of one token's picks cpu_i (indices into top): relu^2(x Wup) Wdown into cpu_y row i
    void cpu_token(const Layer& l, const int* top, const std::vector<int>& cpu_i) {
        namespace dg = maya::ds4::gguf;
        constexpr int kRows = 64;
        const dg::IqCpu& f = cfmt[(size_t) (&l - L.data())];
        const int dim = g.dim, ff = g.ff, N = (int) cpu_i.size();
        std::vector<uint8_t> xq(f.act_bytes), hq((size_t) N * f.h_bytes);
        std::vector<float> u((size_t) N * ff);
        dg::iq_cpu_quant(f.gu_act, cpu_x, dim, xq.data());
        const int GB = (ff + kRows - 1) / kRows, DB = (dim + kRows - 1) / kRows;
        lane->parallel_for(N * GB, [&](int j) {
            const int n = j / GB, b = j % GB;
            const void* ap[1] = {xq.data()};
            float* op[1] = {u.data() + (size_t) n * ff};
            dg::iq_cpu_rows(l.lay.gg_type[1], l.host_blob[(size_t) top[cpu_i[(size_t) n]]], f.gu_row, dim, ap, 1, op,
                            b * kRows, std::min(ff, (b + 1) * kRows));
        });
        lane->parallel_for(N, [&](int n) {
            float* h = u.data() + (size_t) n * ff;
            for (int i = 0; i < ff; ++i) {
                const float r = h[i] > 0.0f ? h[i] : 0.0f;
                h[i] = r * r;
            }
            dg::iq_cpu_quant(f.d_act, h, ff, hq.data() + (size_t) n * f.h_bytes);
        });
        lane->parallel_for(N * DB, [&](int j) {
            const int n = j / DB, b = j % DB;
            const int i = cpu_i[(size_t) n];
            const void* hp[1] = {hq.data() + (size_t) n * f.h_bytes};
            float* op[1] = {cpu_y + (size_t) i * dim};
            dg::iq_cpu_rows(l.lay.gg_type[2], l.host_blob[(size_t) top[i]] + l.lay.trellis[2], f.d_row, ff, hp, 1, op,
                            b * kRows, std::min(dim, (b + 1) * kRows));
        });
    }

    bool layer(int li, int T, std::string& err) {
        Layer& l = L[(size_t) li];
        Dev& d = D[(size_t) l.dev];
        const int nq = g.n_head * g.hd, nk = g.n_kv * g.hd;
        gmark(li, 0, d.s);
        // attention
        k::rms(d.h, l.an, T, g.dim, g.eps, d.xn, d.xn16, d.s);
        if (!matmul(l.q, d.xn, d.xn16, T, d.q, d, err) || !matmul(l.k, d.xn, d.xn16, T, d.k, d, err, true) ||
            !matmul(l.v, d.xn, d.xn16, T, d.v, d, err, true))
            return false;
        ek::qk_norm_rope(d.q, d.k, d.v, l.qn, l.kn, d.pos, T, g.n_head, g.n_kv, l.swa, inv_dev[(size_t) l.dev], g.eps,
                         l.kc, l.vc, d.s);
        ek::attn(d.q, l.kc, l.vc, d.pos, T, g.n_head, g.n_kv, l.swa ? g.window : 0, 1.0f / std::sqrt((float) g.hd), d.att,
                 d.s);
        k::to_f16(d.att, T, nq, nq, d.att16, nq, d.s);
        if (!matmul(l.o, d.att, d.att16, T, d.ao, d, err)) return false;
        ek::post_residual(d.ao, l.pan, l.ars, T, g.dim, g.eps, d.h, d.s);   // h = rms(o) w + h rs (ffn_inp)
        (void) nk;
        gmark(li, 1, d.s);
        // FFN
        k::rms(d.h, l.fn, T, g.dim, g.eps, d.xn, d.xn16, d.s);
        if (!l.moe) {
            if (!matmul(l.up, d.xn, d.xn16, T, d.g, d, err)) return false;
            ek::relu2(d.g, (size_t) T * g.ff_dense, d.g, d.h16, d.s);
            if (!matmul(l.down, d.g, d.h16, T, d.ao, d, err)) return false;
            gmark(li, 2, d.s);
            gmark(li, 3, d.s);
        } else if (T == 1 && o.fast_decode) {
            if (!moe_token(l, d, li, err)) return false;
        } else if (T <= kWinMax && o.fast_decode && win_ok && moe_window(l, d, li, T, err)) {
            // (the window path; false with err empty: too many staged experts - the prompt path below)
        } else {
            if (!err.empty()) return false;
            const float one = 1.0f, zero = 0.0f;
            CB(cublasSgemm(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, g.n_exp, T, g.dim, &one, l.gate, g.dim, d.xn, g.dim, &zero,
                           d.logit, g.n_exp));
            k::route(d.logit, l.bias, T, g.n_exp, g.k_exp, d.top, d.w, d.s);
            // the shared expert into sh, its own norm
            if (!matmul(l.su, d.xn, d.xn16, T, d.g, d, err)) return false;
            ek::relu2(d.g, (size_t) T * g.ff_shared, d.g, d.h16, d.s);
            if (!matmul(l.sd, d.g, d.h16, T, d.sh, d, err)) return false;
            k::rms(d.sh, l.psn, T, g.dim, g.eps, d.sh, nullptr, d.s);
            CK(cudaMemcpyAsync(d.top_h, d.top, (size_t) T * g.k_exp * 4, cudaMemcpyDeviceToHost, d.s));
            std::vector<float> wh((size_t) T * g.k_exp);
            CK(cudaMemcpyAsync(wh.data(), d.w, wh.size() * 4, cudaMemcpyDeviceToHost, d.s));
            CK(cudaStreamSynchronize(d.s));
            const std::vector<int> top(d.top_h, d.top_h + (size_t) T * g.k_exp);
            for (int e : top)
                if (e < 0 || e >= g.n_exp) {
                    err = "layer " + std::to_string(li) + ": routed to expert " + std::to_string(e) + " (non-finite router?)";
                    return false;
                }
            st.profiled += (long) top.size();
            for (int t = 0; t < T; ++t) {   // (rank by weight within the token's picks)
                const int K = g.k_exp;
                std::vector<int> ord((size_t) K);
                for (int i = 0; i < K; ++i) ord[(size_t) i] = i;
                std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                    return wh[(size_t) t * K + a] > wh[(size_t) t * K + b];
                });
                for (int r = 0; r < K && r < 8; ++r) {
                    const int i = ord[(size_t) r], e = top[(size_t) t * K + i];
                    XStat& x = xstat(li, e);
                    ++x.rank[r];
                    x.wsum += wh[(size_t) t * K + i];
                    if (l.res_slot[(size_t) e] >= 0) ++x.vram;
                }
            }
            if (!experts(l, d, T, top, err)) return false;
            ek::expert_norm(d.y, d.invrow, d.top, l.pen, T, g.k_exp, g.dim, g.eps, d.s);
            k::moe_combine(nullptr, d.y, d.invrow, d.w, d.sh, T, g.k_exp, g.dim, g.scale, d.ao, d.s);
        }
        ek::post_residual(d.ao, l.pfn, l.frs, T, g.dim, g.eps, d.h, d.s);   // h = rms(ffn) w + h rs
        gmark(li, 4, d.s);
        return true;
    }

    bool embed(const int* ids, int T, float* h, std::string& err) const {
        const Tensor* emb = pk.get("token_embd.weight");
        for (int t = 0; t < T; ++t) {
            if (ids[t] < 0 || ids[t] >= g.vocab) {
                err = "token id " + std::to_string(ids[t]) + " outside the vocabulary";
                return false;
            }
            if (!gg::host_row(emb->dtype, pk.data(*emb), g.dim, ids[t], &h[(size_t) t * g.dim])) {
                err = "the token embedding's type " + emb->dtype + " is not read here";
                return false;
            }
        }
        return true;
    }

    bool hop(Dev& a, Dev& b, size_t bytes, std::string& err) {
        CK(cudaSetDevice(a.id));
        CK(cudaEventRecord(a.hop, a.s));
        CK(cudaSetDevice(b.id));
        CK(cudaStreamWaitEvent(b.s, a.hop, 0));
        CK(cudaMemcpyPeerAsync(b.h, b.id, a.h, a.id, bytes, b.s));
        return true;
    }

    bool chunk(const int* ids, int T, int pos0, int want, float* logits, std::string& err) {
        const double tc0 = now();
        const bool gp_cfg = gprof;
        if (gprof && T == 1 && gev.empty()) gprof_init();
        gprof = gp_cfg && T == 1;
        const bool ok = chunk_(ids, T, pos0, want, logits, err);
        if (ok && gprof) gprof_collect();
        gprof = gp_cfg;
        if (ok && T == 1) {   // (the decode's timing: every 32 tokens on stderr)
            st.t_token += now() - tc0;
            if (++tok1 % 32 == 0) {
                const double n = 32.0;
                std::fprintf(stderr,
                             "ergo decode: %lld tokens, last 32: %.1f ms/token, routing wait %.1f, CPU lane %.1f ms/token, "
                             "%.1f CPU experts/token (fast %s)\n",
                             tok1, 1e3 * (st.t_token - p_tok) / n, 1e3 * (st.t_sync - p_sync) / n,
                             1e3 * (st.t_lane - p_lane) / n, (double) (st.cpu_experts - p_cpu) / n,
                             o.fast_decode ? "on" : "off");
                if (!gev.empty()) {
                    double dsec[6];
                    for (int k = 0; k < 6; ++k) {
                        dsec[k] = (g_sec[k] - g_prev[k]) / n;
                        g_prev[k] = g_sec[k];
                    }
                    std::fprintf(stderr,
                                 "ergo decode GPU ms/token: attention %.1f, shared %.1f, routing wait+plan+experts %.1f, "
                                 "CPU wait+combine %.1f, same-GPU gaps %.1f, head %.1f\n",
                                 dsec[0], dsec[1], dsec[2], dsec[3], dsec[4], dsec[5]);
                }
                p_tok = st.t_token;
                p_sync = st.t_sync;
                p_lane = st.t_lane;
                p_cpu = st.cpu_experts;
            }
        }
        return ok;
    }
    long long tok1 = 0;
    // MAYA_ERGO_PROF=1: the decode's GPU time by section (events on the main stream, a layer's: start, after the
    // attention, after the shared expert, after the routed experts' kernels, end), summed over the layers and tokens
    bool gprof = false;
    std::vector<std::array<cudaEvent_t, 5>> gev;   // [layer]
    double g_sec[6] = {0, 0, 0, 0, 0, 0}, g_prev[6] = {0, 0, 0, 0, 0, 0};   // attn, shared, wait+plan+experts, cpu+combine, between, head
    cudaEvent_t head0 = nullptr, head1 = nullptr;
    void gmark(int li, int k, cudaStream_t s) {
        if (gprof) cudaEventRecord(gev[(size_t) li][(size_t) k], s);
    }
    double p_tok = 0, p_sync = 0, p_lane = 0;
    long p_cpu = 0;

    void gprof_init() {
        gev.resize(L.size());
        for (size_t li = 0; li < L.size(); ++li) {
            cudaSetDevice((D[(size_t) L[li].dev].id));
            for (auto& e : gev[li]) cudaEventCreate((&e));
        }
        cudaSetDevice((D[(size_t) head_dev].id));
        cudaEventCreate((&head0));
        cudaEventCreate((&head1));
    }
    void gprof_collect() {   // (after the chunk's syncs)
        for (size_t li = 0; li < L.size(); ++li) {
            auto& e = gev[li];
            float ms = 0;
            for (int k = 0; k < 4; ++k)   // (the dense layer 0: its FFN counted as the shared expert's)
                if (cudaEventElapsedTime(&ms, e[(size_t) k], e[(size_t) k + 1]) == cudaSuccess) g_sec[k] += ms;
            if (li + 1 < L.size() && L[li + 1].dev == L[li].dev &&
                cudaEventElapsedTime(&ms, e[4], gev[li + 1][0]) == cudaSuccess)
                g_sec[4] += ms;
        }
        float ms = 0;
        if (cudaEventElapsedTime(&ms, head0, head1) == cudaSuccess) g_sec[5] += ms;
        cudaGetLastError();
    }

    bool chunk_(const int* ids, int T, int pos0, int want, float* logits, std::string& err) {
        ++fwd;
        stats_tick(false);
        if (pos0 + T > o.max_ctx) {
            err = "the context is full (" + std::to_string(o.max_ctx) + ")";
            return false;
        }
        int cur = L[0].dev;
        float* h = D[(size_t) cur].emb_h;
        if (!embed(ids, T, h, err)) return false;
        for (Dev& d : D) {
            for (int t = 0; t < T; ++t) d.pos_h[t] = pos0 + t;
            CK(cudaSetDevice(d.id));
            CK(cudaMemcpyAsync(d.pos, d.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, d.s));
        }
        CK(cudaSetDevice(D[(size_t) cur].id));
        CK(cudaMemcpyAsync(D[(size_t) cur].h, h, (size_t) T * g.dim * 4, cudaMemcpyHostToDevice, D[(size_t) cur].s));
        for (int li = 0; li < g.n_layers; ++li) {
            const int dv = L[(size_t) li].dev;
            if (dv != cur) {
                if (!hop(D[(size_t) cur], D[(size_t) dv], (size_t) T * g.dim * 4, err)) return false;
                cur = dv;
            }
            CK(cudaSetDevice(D[(size_t) dv].id));
            if (!layer(li, T, err)) return false;
            if (const char* dp = ::mm3::env("ERGO_DUMP_HS")) {   // (debugging: every layer's output rows, F32)
                std::vector<float> hh((size_t) T * g.dim);
                CK(cudaMemcpyAsync(hh.data(), D[(size_t) dv].h, hh.size() * 4, cudaMemcpyDeviceToHost, D[(size_t) dv].s));
                CK(cudaStreamSynchronize(D[(size_t) dv].s));
                if (std::FILE* f = std::fopen(dp, li == 0 && pos0 == 0 ? "wb" : "ab")) {
                    std::fwrite(hh.data(), 4, hh.size(), f);
                    std::fclose(f);
                }
            }
            if (o.verbose) {
                CK(cudaStreamSynchronize(D[(size_t) dv].s));
                const int e = gg::launch_errors() + x3::launch_errors();
                if (e) {
                    err = "launch errors: " + std::to_string(e) + " (layer " + std::to_string(li) + ")";
                    return false;
                }
            }
        }
        if (want > 0) {
            Dev& a = D[(size_t) cur];
            Dev& hd = D[(size_t) head_dev];
            if (cur != head_dev && !hop(a, hd, (size_t) T * g.dim * 4, err)) return false;
            CK(cudaSetDevice(hd.id));
            const float* last = hd.h + (size_t) (T - want) * g.dim;
            if (gprof) cudaEventRecord(head0, hd.s);
            k::rms(last, norm1, want, g.dim, g.eps, hd.xn, hd.xn16, hd.s);
            for (int r0 = 0; r0 < want; r0 += kHeadRows) {
                const int nr = std::min(kHeadRows, want - r0);
                if (!matmul(head, hd.xn + (size_t) r0 * g.dim, hd.xn16 + (size_t) r0 * g.dim, nr, hd.lg, hd, err))
                    return false;
                CK(cudaMemcpyAsync(hd.lg_h, hd.lg, (size_t) nr * g.vocab * 4, cudaMemcpyDeviceToHost, hd.s));
                CK(cudaStreamSynchronize(hd.s));
                std::memcpy(logits + (size_t) r0 * g.vocab, hd.lg_h, (size_t) nr * g.vocab * 4);
            }
            if (gprof) cudaEventRecord(head1, hd.s);
        }
        for (Dev& d : D) {
            CK(cudaSetDevice(d.id));
            CK(cudaStreamSynchronize(d.s));
        }
        const int e = gg::launch_errors() + x3::launch_errors();
        if (e) {
            err = "kernel launch errors: " + std::to_string(e);
            return false;
        }
        return true;
    }
};

Model::Model() : p(new Impl) {}
Model::~Model() {
    delete tpe;
    delete p;
}
bool Model::load(const Options& o_in, std::string& err) {
    Options o = o_in;
    if (o.tp > 0) o.tp = 0;
    p->tkey = "ergo-prefill-1";
    p->tfile = o.prefill_tune.empty() ? o.pack + "/prefill-tune.txt" : o.prefill_tune;
    return p->load(o, err);
}
int Model::chunk() const { return p->run_chunk(); }
int Model::chunk_max() const { return p->o.chunk; }
void Model::set_chunk(int c) { p->chunk_run = c; }
void Model::set_prefill_gemm(int b) { gg::set_gemm(b); }
int Model::prefill_gemm() const { return gg::gemm_backend(); }
bool Model::lt_available() const { return gg::gemm_lt_available(); }
std::string Model::tune_key() const { return p->tkey; }
std::string Model::tune_file() const { return p->tfile; }
bool Model::write_tune(const std::string& settings, std::string& err) const {
    std::ofstream f(p->tfile, std::ios::app);
    f << p->tkey << "\t" << settings << "\n";
    if (!f) {
        err = p->tfile + ": cannot write";
        return false;
    }
    return true;
}
int Model::vocab() const { return p->g.vocab; }
int Model::max_ctx() const { return p->o.max_ctx; }
int Model::bos() const { return p->g.bos; }
int Model::eos() const { return p->g.eos; }
const Stats& Model::stats() const { return p->st; }
std::vector<std::string> Model::info_lines() const { return p->info; }
std::vector<std::string> Model::vram_lines() const { return p->vram; }
int Model::draft_block() const { return 0; }
const VisionGeo* Model::vision() const { return nullptr; }
bool Model::encode_image(const uint8_t*, int, int, std::vector<float>&, std::string& err) {
    err = "maya-ergo: no vision";
    return false;
}
void Model::set_images(std::vector<Image>) {}
bool Model::draft(int, int, int, std::vector<int>&, std::vector<float>&, std::string& err) {
    err = "maya-ergo: no DSpark draft";
    return false;
}
bool Model::draft_sampled(int, int, int, const DraftSampling&, const std::vector<float>&, std::vector<int>&,
                          std::vector<float>&, std::vector<std::vector<std::pair<int, float>>>&, std::string& err) {
    err = "maya-ergo: no DSpark draft";
    return false;
}
bool Model::save_profile(const std::string& path, std::string& err) const { return p->write_stats(path, err); }
bool Model::forward(const int* ids, int n, int pos0, int want, float* logits_out, std::string& err) {
    p->last_done = 0;
    want = std::min(want, n);
    const int C = p->run_chunk();
    for (int a = 0; a < n; a += C) {
        const int T = std::min(C, n - a);
        const int first = n - want;
        const int w0 = std::max(first, a), w1 = a + T;
        const int w = logits_out && w1 > w0 ? w1 - w0 : 0;
        if (w > 0 && w0 != a + T - w) {
            err = "internal: logits rows";
            return false;
        }
        if (!p->chunk(ids + a, T, pos0 + a, w, w > 0 ? logits_out + (size_t) (w0 - first) * p->g.vocab : nullptr, err))
            return false;
        p->last_done = a + T;
    }
    p->last_done = n;
    return true;
}
void Model::set_progress(std::function<bool(int)>) {}
int Model::done() const { return p->last_done; }
bool Model::pipelined() const { return false; }
bool Model::forward_ppl(const int*, int, std::string& err) {
    err = "forward_ppl: the tensor-parallel path's (not in maya-ergo)";
    return false;
}
const std::vector<double>& Model::ppl_nll() const {
    static const std::vector<double> none;
    return none;
}
int Model::seqs() const { return 1; }
void Model::bind(int) {}
bool Model::ablate_loaded() const { return false; }
void Model::set_ablate(bool) {}
bool Model::ablating() const { return false; }
int Model::late_check(bool) { return 0; }   // (Ergo's placement keeps its own reserve)
bool Model::forward_rows(const int* ids, const int* seq, const int* pos, int R, float* logits_out, std::string& err) {
    for (int r = 0; r < R; ++r) {
        if (seq[r] != 0) {
            err = "forward_rows: maya-ergo runs one conversation";
            return false;
        }
        if (!forward(ids + r, 1, pos[r], 1, logits_out + (size_t) r * vocab(), err)) return false;
    }
    return true;
}
int Model::pipe_stages() const { return 1; }
int Model::pipe_busy() const { return 0; }
bool Model::pipe_tick(const int*, const int*, const int*, int, int, std::string& err) {
    err = "pipe_tick: no pipeline in maya-ergo";
    return false;
}
bool Model::pipe_take(int&, std::vector<float>&) { return false; }
void Model::pipe_drop() {}
bool Model::forward_cands(const int* ids, int n, int pos0, int want, Cands& c, std::string& err) {
    want = std::max(0, std::min(want, n));
    std::vector<float> lg((size_t) want * vocab());
    if (!forward(ids, n, pos0, want, lg.data(), err)) return false;
    c.top.assign((size_t) want, {});
    c.ex.assign((size_t) want, {});
    for (int r = 0; r < want; ++r)
        host_cands(lg.data() + (size_t) r * vocab(), vocab(), c.kc, c.extra, c.top[(size_t) r], c.ex[(size_t) r]);
    return true;
}

}  // namespace mm3
