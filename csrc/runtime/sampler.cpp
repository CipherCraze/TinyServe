#include "tinyserve/sampler.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

void validate_sampling(const SamplingParams& p) {
    if (!(p.temperature >= 0.f))  // also rejects NaN
        throw std::invalid_argument("sampling: temperature must be >= 0");
    if (p.top_k < 0) throw std::invalid_argument("sampling: top_k must be >= 0");
    if (!(p.top_p > 0.f && p.top_p <= 1.f))
        throw std::invalid_argument("sampling: top_p must be in (0, 1]");
}

int32_t argmax_cpu(const float* logits, int V) {
    return static_cast<int32_t>(std::max_element(logits, logits + V) - logits);
}

Sampler::Sampler(const SamplingParams& params) : p_(params), rng_(params.seed) {
    validate_sampling(p_);
}

double Sampler::uniform() {
    return static_cast<double>(rng_() >> 11) * (1.0 / 9007199254740992.0);  // / 2^53
}

int32_t Sampler::sample(const float* logits, int V) {
    if (V < 1) throw std::invalid_argument("sampling: V must be >= 1");
    if (p_.greedy()) return argmax_cpu(logits, V);

    // Unnormalized softmax probability of token i: exp((logit_i - max) / T). Computed ONCE per
    // candidate and stored by token id in wt_ (float exp; sums are accumulated in double).
    // Below e^-80 the weight is set to exactly 0: such a token has probability < 1e-34, and
    // exp() would return a denormal float there, which x86 CPUs process ~100x slower. Real GPT-2
    // logits span ~100 units, so without this most of the vocabulary hits that slow path
    // (measured on Day 11: it made sampling ~3x slower).
    const float inv_t = 1.f / p_.temperature;
    const float max_logit = logits[argmax_cpu(logits, V)];
    auto weight = [&](int32_t i) {
        const float x = (logits[i] - max_logit) * inv_t;
        return x < -80.f ? 0.f : std::exp(x);
    };
    wt_.resize(V);
    const bool use_k = p_.top_k > 0 && p_.top_k < V, use_p = p_.top_p < 1.f;

    // Plain temperature sampling needs no ordering: walk the tokens in id order.
    if (!use_k && !use_p) {
        double total = 0;
        for (int i = 0; i < V; ++i) total += (wt_[i] = weight(i));
        const double u = uniform() * total;
        double acc = 0;
        for (int i = 0; i < V; ++i)
            if (u < (acc += wt_[i])) return i;
        return V - 1;  // only reachable through floating-point rounding
    }

    // A strict total order: higher logit first, ties by lower token id. Every selection below
    // therefore gives the same tokens in the same order on every platform.
    auto before = [logits](int32_t a, int32_t b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    };
    // Puts the m best tokens, best first, into idx_[0 .. m). One pass over the vocabulary with a
    // heap of the m best so far whose top is the WORST of them: almost every token is rejected
    // after one comparison, so for small m this is much cheaper than std::nth_element over all
    // V tokens (measured on Day 11 with real GPT-2 logits). For large m nth_element is better.
    auto select_top = [&](int m) {
        if (m * 16 > V) {  // many winners (very flat distribution): the heap would churn
            idx_.resize(V);
            for (int32_t i = 0; i < V; ++i) idx_[i] = i;
            std::nth_element(idx_.begin(), idx_.begin() + m, idx_.end(), before);
            idx_.resize(m);
            std::sort(idx_.begin(), idx_.end(), before);
            return;
        }
        idx_.clear();
        for (int32_t i = 0; i < V; ++i) {
            if (static_cast<int>(idx_.size()) < m) {
                idx_.push_back(i);
                std::push_heap(idx_.begin(), idx_.end(), before);
            } else if (before(i, idx_.front())) {
                std::pop_heap(idx_.begin(), idx_.end(), before);
                idx_.back() = i;
                std::push_heap(idx_.begin(), idx_.end(), before);
            }
        }
        std::sort(idx_.begin(), idx_.end(), before);
    };

    // 1. top-k: the k best, best first. Only their weights are needed.
    int n;  // candidates are idx_[0 .. n)
    double total = 0;
    if (use_k) {
        n = p_.top_k;
        select_top(n);
        for (int i = 0; i < n; ++i) total += (wt_[idx_[i]] = weight(idx_[i]));
    } else {
        n = V;
        for (int i = 0; i < V; ++i) total += (wt_[i] = weight(i));
    }

    // 2. top-p: the smallest best-first prefix whose probability reaches top_p (at least 1).
    // Without top-k nothing is sorted yet, and sorting all 50257 tokens every step is slow: take
    // the best 64, and only if they don't reach top_p yet the best 256, 1024, ... (exact).
    if (use_p) {
        const double target = p_.top_p * total;
        int m = use_k ? n : std::min(V, 64);
        for (;;) {
            if (!use_k) select_top(m);
            double cum = 0;
            int keep = 0;
            while (keep < m && cum < target) cum += wt_[idx_[keep++]];
            if (cum >= target || m == n) {
                n = std::max(keep, 1);
                total = cum;
                break;
            }
            m = std::min(n, m * 4);
        }
    }

    // 3. Draw: walk the candidates until the running sum passes u * total.
    const double u = uniform() * total;
    double acc = 0;
    for (int i = 0; i < n; ++i)
        if (u < (acc += wt_[idx_[i]])) return idx_[i];
    return idx_[n - 1];  // only reachable through floating-point rounding
}
