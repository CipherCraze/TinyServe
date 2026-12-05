// Generate tokens from the command line and time it (plan §15.1, §16).
//
// Runs one prompt through the KV-cached engine: one prefill step, then one decode step per new
// token, and reports the time to first token (prefill) and the decode speed separately. It is
// also the program to profile:
//
//   nsys profile --trace=cuda,nvtx,osrt -o results/nsys_decode_b1 \
//       build/generate_cli --ids 464,2068,7586 --max-tokens 128
//
// Usage: generate_cli [options]
//   --weights PATH        model.safetensors (default weights/gpt2/model.safetensors)
//   --ids 1,2,3           prompt token ids (from tiktoken's gpt2 encoding)
//   --prompt-len N        instead of --ids: N pseudo-random token ids (speed does not depend on
//                         which tokens they are)
//   --max-tokens N        new tokens to generate (default 128)
//   --temperature T, --top-k K, --top-p P, --seed S   sampling (default greedy: T = 0)
//   --no-eos              keep going after the end-of-text token
//   --warmup N            untimed generations first (default 1: CUDA/cuBLAS setup)
//   --repeat N            timed generations (default 3); the median is reported
//   --quiet               do not print the generated ids
// Day 22 extends this with several concurrent requests through the engine.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tinyserve/model.h"
#include "tinyserve/nvtx.h"
#include "tinyserve/sampler.h"

namespace {

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> ids;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) ids.push_back(std::stoi(item));
    return ids;
}

struct RunResult {
    std::vector<int32_t> tokens;
    double prefill_ms = 0;  // time to first token
    double decode_ms = 0;   // all decode steps (tokens 2 .. n)
};

// The same loop as GPT2Model::generate, with the two phases timed separately.
RunResult run_once(GPT2Model& model, const std::vector<int32_t>& ids, int max_new,
                   const SamplingParams& sp, bool stop_at_eos) {
    Sampler sampler(sp);
    RunResult r;
    auto next_token = [&](const BatchPlan& plan) {
        if (sp.greedy()) return model.forward_greedy(plan)[0];
        const std::vector<float> logits = model.forward(plan);
        NvtxRange s("sample (CPU)");
        return sampler.sample(logits.data(), model.config().vocab_size);
    };
    int len = static_cast<int>(ids.size());
    auto t0 = clk::now();
    for (int step = 0; step < max_new && len < model.max_tokens(); ++step) {
        const int32_t next = (step == 0)
                                 ? next_token(BatchPlan::prefill(0, 0, ids))
                                 : next_token(BatchPlan::decode({{0, len - 1, r.tokens.back()}}));
        if (step == 0) {
            r.prefill_ms = ms_since(t0);
            t0 = clk::now();
        }
        r.tokens.push_back(next);
        ++len;
        if (stop_at_eos && next == model.config().eos_token) break;
    }
    if (r.tokens.size() > 1) r.decode_ms = ms_since(t0);
    return r;
}

[[noreturn]] void usage(const char* msg) {
    fprintf(stderr, "generate_cli: %s (see the comment at the top of generate_cli.cpp)\n", msg);
    std::exit(2);
}

}  // namespace

int main(int argc, char** argv) {
    std::string weights = "weights/gpt2/model.safetensors";
    std::vector<int32_t> ids;
    int prompt_len = 0, max_new = 128, warmup = 1, repeat = 3;
    bool stop_at_eos = true, quiet = false;
    SamplingParams sp;
    sp.temperature = 0.f;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) usage(("missing value after " + a).c_str());
            return argv[++i];
        };
        try {
            if (a == "--weights")
                weights = val();
            else if (a == "--ids")
                ids = parse_ids(val());
            else if (a == "--prompt-len")
                prompt_len = std::stoi(val());
            else if (a == "--max-tokens")
                max_new = std::stoi(val());
            else if (a == "--temperature")
                sp.temperature = std::stof(val());
            else if (a == "--top-k")
                sp.top_k = std::stoi(val());
            else if (a == "--top-p")
                sp.top_p = std::stof(val());
            else if (a == "--seed")
                sp.seed = std::stoull(val());
            else if (a == "--warmup")
                warmup = std::stoi(val());
            else if (a == "--repeat")
                repeat = std::max(1, std::stoi(val()));
            else if (a == "--no-eos")
                stop_at_eos = false;
            else if (a == "--quiet")
                quiet = true;
            else
                usage(("unknown option " + a).c_str());
        } catch (const std::logic_error&) {  // std::stoi & co. on a bad number
            usage(("bad value for " + a).c_str());
        }
    }
    if (prompt_len > 0) {
        std::mt19937 rng(1234);
        ids.clear();
        for (int i = 0; i < prompt_len; ++i) ids.push_back(static_cast<int32_t>(rng() % 50000));
    }
    if (ids.empty())
        ids = {464, 2068, 7586, 21831, 18045, 625, 262, 16931, 3290};  // "The quick
                                                                       // brown fox ..."
    try {
        validate_sampling(sp);
        GPT2Model model(weights, /*max_tokens=*/1024, /*num_slots=*/1);
        for (int i = 0; i < warmup; ++i) {
            NvtxRange w("warmup");
            run_once(model, ids, std::min(max_new, 8), sp, stop_at_eos);
        }
        std::vector<RunResult> runs;
        for (int i = 0; i < repeat; ++i) {
            NvtxRange g("generate");
            runs.push_back(run_once(model, ids, max_new, sp, stop_at_eos));
        }
        // Median run by total time.
        std::sort(runs.begin(), runs.end(), [](const RunResult& a, const RunResult& b) {
            return a.prefill_ms + a.decode_ms < b.prefill_ms + b.decode_ms;
        });
        const RunResult& m = runs[runs.size() / 2];
        if (!quiet) {
            printf("tokens:");
            for (int32_t t : m.tokens) printf(" %d", t);
            printf("\n");
        }
        const int n_decode = static_cast<int>(m.tokens.size()) - 1;
        printf("prompt %zu tokens, generated %zu (%s), median of %d runs\n", ids.size(),
               m.tokens.size(), sp.greedy() ? "greedy" : "sampled", repeat);
        printf("  time to first token (prefill): %8.2f ms\n", m.prefill_ms);
        if (n_decode > 0)
            printf("  decode: %d tokens in %.1f ms = %.2f ms/token = %.1f tokens/s\n", n_decode,
                   m.decode_ms, m.decode_ms / n_decode, 1000.0 * n_decode / m.decode_ms);
    } catch (const std::exception& e) {
        fprintf(stderr, "generate_cli: %s\n", e.what());
        return 1;
    }
    return 0;
}
