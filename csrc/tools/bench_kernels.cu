// Micro-benchmarks for every custom memory-bound kernel (plan §9, §15).
//
// For each kernel and shape it reports the time per launch and the ACHIEVED BANDWIDTH:
//     GB/s = (minimum bytes the kernel must read + write) / time
// These kernels do almost no math per byte, so bandwidth, compared with what the GPU can do,
// is the number that says how good they are. Two references are printed:
//   - "peak": theoretical DRAM bandwidth from the memory clock and bus width;
//   - "copy": a plain device-to-device cudaMemcpy, i.e. what is achievable in practice.
//
// Shapes: N = 8192 rows (12 MB per [N, 768] tensor: much bigger than L2, so this measures DRAM),
// N = 512 (a long prompt; partly served from L2, so it can beat "peak") and N = 1 (one decode
// token: pure launch/latency cost, GB/s is meaningless there and not printed).
//
// Usage: bench_kernels [--csv results/file.csv] [--label name]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/kernels.h"

namespace {

constexpr int C = 768, F = 3072, H = 12, D = 64;  // GPT-2 small

struct Row {
    std::string kernel, shape;
    double bytes, us;
};

// Median time per launch, in microseconds, of fn() launched back to back.
double time_us(const std::function<void()>& fn) {
    for (int i = 0; i < 20; ++i) fn();  // warm-up (clocks, caches, lazy module loading)
    CUDA_CHECK(cudaDeviceSynchronize());
    // Enough launches per measurement for ~2 ms of work.
    GpuTimer t;
    t.tic();
    fn();
    const float one_ms = std::max(t.toc_ms(), 0.001f);
    const int iters = std::clamp(static_cast<int>(2.0f / one_ms), 20, 2000);
    std::vector<double> samples;
    for (int rep = 0; rep < 9; ++rep) {
        t.tic();
        for (int i = 0; i < iters; ++i) fn();
        samples.push_back(1000.0 * t.toc_ms() / iters);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

// Fills a half buffer with N(0, scale) values (well inside FP16 range, so repeated in-place
// launches never overflow).
void fill(half* p, size_t n, float scale, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<half> h(n);
    for (auto& x : h) x = __float2half(nd(rng));
    CUDA_CHECK(cudaMemcpy(p, h.data(), n * sizeof(half), cudaMemcpyHostToDevice));
}

double peak_gbs() {
    int dev = 0, clk = 0, bus = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&clk, cudaDevAttrMemoryClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev));
    return 2.0 * clk * 1e3 * (bus / 8.0) / 1e9;
}

}  // namespace

int main(int argc, char** argv) {
    std::string csv, label = "current";
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--csv") && i + 1 < argc)
            csv = argv[++i];
        else if (!std::strcmp(argv[i], "--label") && i + 1 < argc)
            label = argv[++i];
    }
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        fprintf(stderr, "bench_kernels: no CUDA device\n");
        return 1;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const double peak = peak_gbs();

    const int NMAX = 8192, V = 50257, MAX_SEQ = 1024, SLOTS = 32;
    // Buffers big enough for the largest shape.
    half *x = dalloc<half>((size_t)NMAX * C), *delta = dalloc<half>((size_t)NMAX * C),
         *ln = dalloc<half>((size_t)NMAX * C), *fc = dalloc<half>((size_t)NMAX * F),
         *qkv = dalloc<half>((size_t)NMAX * 3 * C), *q = dalloc<half>((size_t)NMAX * C),
         *wte = dalloc<half>((size_t)V * C), *wpe = dalloc<half>((size_t)MAX_SEQ * C),
         *g = dalloc<half>(C), *b = dalloc<half>(C), *bias = dalloc<half>(3 * C),
         *bfc = dalloc<half>(F);
    const size_t cache_n = (size_t)SLOTS * H * MAX_SEQ * D;
    half *kc = dalloc<half>(cache_n), *vc = dalloc<half>(cache_n), *att = dalloc<half>(SLOTS * C);
    int *ids = dalloc<int>(NMAX), *pos = dalloc<int>(NMAX), *tslot = dalloc<int>(NMAX),
        *seq_slot = dalloc<int>(SLOTS), *seq_len = dalloc<int>(SLOTS);
    char *copy_src = dalloc<char>((size_t)NMAX * C * 2),
         *copy_dst = dalloc<char>((size_t)NMAX * C * 2);

    fill(x, (size_t)NMAX * C, 1.f, 1);
    fill(delta, (size_t)NMAX * C, 0.f, 2);  // zeros: the in-place residual add stays bounded
    fill(fc, (size_t)NMAX * F, 1.f, 3);
    fill(qkv, (size_t)NMAX * 3 * C, 1.f, 4);
    fill(wte, (size_t)V * C, 0.1f, 5);
    fill(wpe, (size_t)MAX_SEQ * C, 0.1f, 6);
    fill(g, C, 1.f, 7);
    fill(b, C, 0.1f, 8);
    fill(bias, 3 * C, 0.1f, 9);
    fill(bfc, F, 0.f, 10);  // zero bias: repeated in-place GELU stays bounded
    fill(kc, cache_n, 1.f, 11);
    fill(vc, cache_n, 1.f, 12);
    {
        std::mt19937 rng(13);
        std::vector<int> hid(NMAX), hpos(NMAX), hslot(NMAX), hss(SLOTS), hsl(SLOTS, MAX_SEQ);
        for (int i = 0; i < NMAX; ++i) {
            hid[i] = rng() % V;
            hpos[i] = i % MAX_SEQ;
            hslot[i] = (i / MAX_SEQ) % SLOTS;
        }
        for (int s = 0; s < SLOTS; ++s) hss[s] = s;
        CUDA_CHECK(cudaMemcpy(ids, hid.data(), NMAX * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(pos, hpos.data(), NMAX * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tslot, hslot.data(), NMAX * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(seq_slot, hss.data(), SLOTS * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(seq_len, hsl.data(), SLOTS * 4, cudaMemcpyHostToDevice));
    }

    std::vector<Row> rows;
    auto add = [&](const std::string& k, const std::string& shape, double bytes,
                   const std::function<void()>& fn) {
        rows.push_back({k, shape, bytes, time_us(fn)});
    };
    const double h2 = sizeof(half);

    // Reference: device-to-device copy of one [N, 768] tensor (reads + writes N*C*2 bytes).
    add("copy (cudaMemcpy D2D)", "N=8192", 2.0 * NMAX * C * h2, [&] {
        CUDA_CHECK(
            cudaMemcpyAsync(copy_dst, copy_src, (size_t)NMAX * C * 2, cudaMemcpyDeviceToDevice));
    });

    for (int N : {8192, 512, 1}) {
        const std::string s = "N=" + std::to_string(N);
        // embedding: 2 table rows read + 1 row written per token (+ ids/pos).
        add("embedding", s, 3.0 * N * C * h2 + 8.0 * N,
            [&] { launch_embedding(ids, pos, wte, wpe, x, N, C); });
        // layernorm: read x, write out (+ gamma, beta).
        add("layernorm", s, 2.0 * N * C * h2 + 2.0 * C * h2,
            [&] { launch_layernorm(x, g, b, ln, N, C, 1e-5f); });
        // residual_bias_layernorm: read x, delta; write x, ln_out (+ bias, gamma, beta).
        add("residual_bias_layernorm", s, 4.0 * N * C * h2 + 3.0 * C * h2,
            [&] { launch_residual_bias_layernorm(x, delta, b, g, b, ln, N, C, 1e-5f); });
        // bias_gelu on the MLP hidden layer [N, 3072], in place.
        add("bias_gelu (C=3072)", s, 2.0 * N * F * h2 + F * h2,
            [&] { launch_bias_gelu(fc, bfc, N, F); });
        // split_qkv_cache: read qkv [N, 3C]; write q [N, C] and k, v into the cache.
        add("split_qkv_cache", s, 6.0 * N * C * h2 + 3.0 * C * h2 + 8.0 * N, [&] {
            launch_split_qkv_cache(qkv, bias, q, kc, vc, tslot, pos, N, H, D, MAX_SEQ, 1.f / 8.f);
        });
    }
    // decode attention at the full context length: reads all cached keys + values.
    for (int B : {1, 8, 32}) {
        const int T = MAX_SEQ;
        add("decode_attention (T=1024)", "B=" + std::to_string(B),
            2.0 * B * H * T * D * h2 + 2.0 * B * C * h2,
            [&] { launch_decode_attention(q, kc, vc, att, seq_slot, seq_len, B, H, D, MAX_SEQ); });
    }

    // ---- report ----
    double copy_gbs = rows[0].bytes / (rows[0].us * 1e3);
    printf("bench_kernels [%s] on %s (sm_%d%d, %d SMs, L2 %.1f MiB)\n", label.c_str(), prop.name,
           prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / 1048576.0);
    printf("theoretical peak %.0f GB/s, measured copy %.0f GB/s\n\n", peak, copy_gbs);
    printf("| %-26s | %-7s | %10s | %8s | %8s |\n", "kernel", "shape", "time (us)", "GB/s",
           "% copy");
    printf("|%s|%s|%s|%s|%s|\n", std::string(28, '-').c_str(), std::string(9, '-').c_str(),
           std::string(12, '-').c_str(), std::string(10, '-').c_str(),
           std::string(10, '-').c_str());
    for (const Row& r : rows) {
        const double gbs = r.bytes / (r.us * 1e3);
        if (r.shape == "N=1")
            printf("| %-26s | %-7s | %10.2f | %8s | %8s |\n", r.kernel.c_str(), r.shape.c_str(),
                   r.us, "-", "-");
        else
            printf("| %-26s | %-7s | %10.2f | %8.1f | %7.0f%% |\n", r.kernel.c_str(),
                   r.shape.c_str(), r.us, gbs, 100.0 * gbs / copy_gbs);
    }
    if (!csv.empty()) {
        FILE* f = fopen(csv.c_str(), "w");
        if (!f) {
            fprintf(stderr, "cannot write %s\n", csv.c_str());
            return 1;
        }
        fprintf(f, "label,gpu,kernel,shape,bytes,time_us,gbs,peak_gbs,copy_gbs\n");
        for (const Row& r : rows)
            fprintf(f, "%s,%s,%s,%s,%.0f,%.3f,%.2f,%.1f,%.1f\n", label.c_str(), prop.name,
                    r.kernel.c_str(), r.shape.c_str(), r.bytes, r.us, r.bytes / (r.us * 1e3), peak,
                    copy_gbs);
        fclose(f);
        printf("\nwrote %s\n", csv.c_str());
    }
    return 0;
}
