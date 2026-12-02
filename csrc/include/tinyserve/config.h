#pragma once
// GPT-2 small (124M) hyperparameters (plan §3.1).

#include <cstdint>

struct GPT2Config {
    int vocab_size = 50257;  // V
    int max_seq = 1024;      // T_max
    int n_embd = 768;        // C (d_model)
    int n_layer = 12;        // L
    int n_head = 12;         // H
    int head_dim = 64;       // D = C / H
    int mlp_hidden = 3072;   // 4C
    float ln_eps = 1e-5f;
    int eos_token = 50256;

    // 124,439,808 for GPT-2 small with tied embeddings (checked on Day 2).
    static constexpr int64_t kExpectedParams = 124439808;
};
