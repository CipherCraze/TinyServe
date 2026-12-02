#pragma once
// GPT-2 weights living on the GPU in FP16 (plan §7.3).
//
// All tensors share ONE contiguous device allocation (`device_buffer`); the struct just holds
// pointers into it. Linear weights keep HF's Conv1D layout [in_features, out_features].

#include <cuda_fp16.h>

#include <array>
#include <cstddef>
#include <string>

#include "tinyserve/config.h"

struct LayerWeights {
    half *ln1_g, *ln1_b, *w_qkv, *b_qkv, *w_attn_proj, *b_attn_proj;
    half *ln2_g, *ln2_b, *w_fc, *b_fc, *w_mlp_proj, *b_mlp_proj;
};

struct GPT2Weights {
    half *wte = nullptr, *wpe = nullptr, *lnf_g = nullptr, *lnf_b = nullptr;
    std::array<LayerWeights, 12> layers{};
    size_t total_params = 0;

    void* device_buffer = nullptr;  // owns all the memory above
    size_t device_bytes = 0;
};

// Reads model.safetensors (F32), converts to FP16 on the GPU and fills the struct.
// Throws std::runtime_error if a tensor is missing, has the wrong shape, or isn't F32.
GPT2Weights load_gpt2_weights(const std::string& path, const GPT2Config& cfg = GPT2Config{});

// Frees device_buffer and clears all pointers.
void free_gpt2_weights(GPT2Weights& w);
