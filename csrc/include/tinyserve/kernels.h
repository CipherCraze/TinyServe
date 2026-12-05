#pragma once
// Launch functions for every TinyServe CUDA kernel (plan §5).
// Each kernel lives in csrc/kernels/*.cu; this header is plain C++ so .cpp files can call them.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

// csrc/kernels/convert.cu — used by the weight loader (plan §7.3, step 3).
void launch_f32_to_f16(const float* in, half* out, size_t n, cudaStream_t stream = 0);

// csrc/kernels/embedding.cu (plan §9.1): out[t] = wte[ids[t]] + wpe[pos[t]].
// ids, pos: device int32 [N]; wte [V, C], wpe [T_max, C], out [N, C]. C must be even.
void launch_embedding(const int* ids, const int* pos, const half* wte, const half* wpe, half* out,
                      int N, int C, cudaStream_t stream = 0);

// csrc/kernels/layernorm.cu (plan §9.2): per-row LayerNorm, FP32 statistics. C <= 1024.
// x, out: [rows, C]; gamma, beta: [C]. out must not alias x.
void launch_layernorm(const half* x, const half* gamma, const half* beta, half* out, int rows,
                      int C, float eps, cudaStream_t stream = 0);

// csrc/kernels/layernorm.cu (plan §9.2), fused:
//   x_inout = x_inout + delta + bias  (in place);  ln_out = LayerNorm(x_inout; gamma, beta)
// x_inout, delta, ln_out: [rows, C]; bias, gamma, beta: [C]. C <= 1024. No aliasing.
void launch_residual_bias_layernorm(half* x_inout, const half* delta, const half* bias,
                                    const half* gamma, const half* beta, half* ln_out, int rows,
                                    int C, float eps, cudaStream_t stream = 0);

// csrc/kernels/qkv_split_cache.cu (plan §9.4, Day 5 version without the KV cache):
// qkv [N, 3C] (no bias) -> q, k, v [N, H, D] with bias added; q also multiplied by q_scale.
void launch_split_qkv(const half* qkv, const half* b_qkv, half* q, half* k, half* v, int N, int H,
                      int D, float q_scale, cudaStream_t stream = 0);

// csrc/kernels/qkv_split_cache.cu (plan §9.4, Day 8): as above, but token t's k and v are written
// into the KV cache (one layer: [num_slots, H, max_seq, D]) at slot tok_slot[t], position
// tok_pos[t]. q [N, H, D] as before. tok_slot, tok_pos: device int32 [N].
void launch_split_qkv_cache(const half* qkv, const half* b_qkv, half* q, half* k_cache,
                            half* v_cache, const int* tok_slot, const int* tok_pos, int N, int H,
                            int D, int max_seq, float q_scale, cudaStream_t stream = 0);

// csrc/kernels/attention_naive.cu (plan §9.5): causal attention for ONE sequence of T tokens.
// q (pre-scaled by 1/sqrt(D)), k, v: [T, H, D]; out: [T, H, D] = [T, C].
// scores: float scratch of H * T * T elements.
void launch_attention_naive(const half* q, const half* k, const half* v, half* out, float* scores,
                            int T, int H, int D, cudaStream_t stream = 0);

// csrc/kernels/attention_naive.cu, Day 8: the same attention reading keys/values from the KV
// cache (one layer: [num_slots, H, max_seq, D]). The T queries q [T, H, D] are at positions
// start_pos .. start_pos+T-1 of `slot`; they attend to cached positions 0 .. start_pos+T-1,
// which must already be written. Positions beyond that are never read.
// scores: float scratch of H * T * (start_pos + T) elements.
void launch_attention_naive_cache(const half* q, const half* k_cache, const half* v_cache,
                                  half* out, float* scores, int slot, int start_pos, int T, int H,
                                  int D, int max_seq, cudaStream_t stream = 0);

// csrc/kernels/attention_decode.cu (plan §9.7, Day 9): one query per sequence.
// q, out: [B, H, D] (q pre-scaled by 1/sqrt(D)). Sequence b attends to positions
// 0 .. seq_len[b]-1 of KV-cache slot seq_slot[b] (one layer: [num_slots, H, max_seq, D]).
// seq_slot, seq_len: device int32 [B]; 1 <= seq_len[b] <= max_seq. head_dim D <= 128.
// Throws std::invalid_argument for an unsupported D or max_seq.
void launch_decode_attention(const half* q, const half* k_cache, const half* v_cache, half* out,
                             const int* seq_slot, const int* seq_len, int B, int H, int D,
                             int max_seq, cudaStream_t stream = 0);

// csrc/kernels/sampling.cu (plan §9.9, Day 11): out[b] = index of the largest value in row b of
// logits [B, V] (FP32). Exact ties go to the lowest index, like torch.argmax. out: device int32
// [B].
void launch_argmax(const float* logits, int B, int V, int* out, cudaStream_t stream = 0);

// csrc/kernels/sampling.cu (plan §8.2, Day 11): dst[b, :] = src[idx[b], :].
// src [*, C], dst [B, C]; idx: device int32 [B]. C must be even. Used to give the LM head only
// each sequence's last token.
void launch_gather_rows(const half* src, const int* idx, half* dst, int B, int C,
                        cudaStream_t stream = 0);

// csrc/kernels/bias_act.cu (plan §9.3). x: [rows, C] updated in place; b: [C]. C must be even.
void launch_bias_add(half* x, const half* b, int rows, int C, cudaStream_t stream = 0);
void launch_bias_gelu(half* x, const half* b, int rows, int C, cudaStream_t stream = 0);
