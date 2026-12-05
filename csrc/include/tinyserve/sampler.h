#pragma once
// Picking the next token from the logits (plan §11). CPU only, no CUDA needed.
//
//   temperature == 0           : greedy, the highest logit (the GPU argmax does this in the model)
//   temperature  > 0           : sample from softmax(logits / temperature), optionally limited to
//     top_k > 0                : ... the k highest logits, then
//     top_p < 1                : ... the smallest set of most likely tokens whose probability
//                                    adds up to >= top_p ("nucleus" sampling)
// Same order as Hugging Face: temperature, then top-k, then top-p on what top-k kept.
//
// Reproducible: a Sampler with the same seed gives the same tokens for the same logits. It uses
// std::mt19937_64 (whose output the C++ standard fixes exactly) and converts its bits to a
// uniform number itself, because std::uniform_real_distribution differs between compilers.
// Candidates are ordered deterministically (higher logit first, ties by lower token id).

#include <cstdint>
#include <random>
#include <vector>

struct SamplingParams {
    float temperature = 1.f;  // 0 = greedy
    int top_k = 0;            // 0 = no limit
    float top_p = 1.f;        // 1 = no limit; must be in (0, 1]
    uint64_t seed = 0;        // per request: same seed, same output

    bool greedy() const { return temperature == 0.f; }
};

// Throws std::invalid_argument for temperature < 0, top_k < 0 or top_p outside (0, 1].
void validate_sampling(const SamplingParams& p);

// Index of the largest logit; the first one on an exact tie (like torch.argmax).
int32_t argmax_cpu(const float* logits, int V);

class Sampler {
public:
    explicit Sampler(const SamplingParams& params);  // validates
    const SamplingParams& params() const { return p_; }

    // Draws one token from logits[0 .. V-1]. Advances the random state (except when greedy).
    int32_t sample(const float* logits, int V);

private:
    double uniform();  // [0, 1) from 53 random bits

    SamplingParams p_;
    std::mt19937_64 rng_;
    std::vector<int32_t> idx_;  // candidate token ids (reused between calls)
    std::vector<float> wt_;     // unnormalized probability by token id (candidates only)
};
