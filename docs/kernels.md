# TinyServe — Kernels (v0)

> Status: **v0** (Day 7), updated Day 8 (KV cache), Day 9 (decode attention), Day 10
> (vectorized LayerNorm, measured bandwidth) and Day 11 (gather, argmax). Every kernel in the engine today: what it
> computes, how it is launched, the memory layout it expects, and how it is tested. Later versions
> add the decode and FlashAttention-style kernels plus measured bandwidth (Day 10) and roofline
> numbers (Day 19).

## Conventions

- **Storage FP16, math FP32.** Every kernel loads `half`, converts to `float`, computes, and
  rounds back to `half` once when storing. Reductions (sums, max) are always in FP32.
- **Row-major tensors**, no padding. Token-major activations: `[N, C]` means N tokens × C
  channels, row `t` starts at `t * C`.
- **Notation (GPT-2 small):** `C = 768` width, `H = 12` heads, `D = 64` head dim, `F = 3072`
  MLP width, `V = 50257` vocabulary, `T`/`N` = tokens in this call.
- **Launch functions.** Each kernel has a plain C++ `launch_*` wrapper in
  [`csrc/include/tinyserve/kernels.h`](../csrc/include/tinyserve/kernels.h) that validates the
  arguments (throws `std::invalid_argument`), computes the grid, launches, and runs
  `KERNEL_CHECK()` (`cudaGetLastError`; with `-DTINYSERVE_DEBUG_SYNC` it also synchronizes so an
  error is reported at the kernel that caused it).
- **Bytes moved** below is the minimum DRAM traffic per call, the number that matters for these
  memory-bound kernels. `bench_kernels` (Day 10) measures achieved GB/s against it; results and
  the before/after table are in [`results/bench_kernels.md`](../results/bench_kernels.md).

**Measured on the RTX 3050 laptop (Day 10, N = 8192 rows, copy speed = 150 GB/s):**

| Kernel | GB/s | % of copy |
|---|---:|---:|
| `embedding` | 153 | 100% |
| `layernorm` | 153 | 100% (was 53 before Day 10) |
| `residual_bias_layernorm` | 155 | 100% (was 73 before Day 10) |
| `bias_gelu` | 155 | 100% |
| `split_qkv_cache` | 155 | 100% |
| `decode_attention` (T = 1024) | 17 / 76 / 96 at B = 1 / 8 / 32 | 11% / 50% / 64% |

## Where each kernel runs in one forward pass (plan §8.2)

```
embedding ─► layernorm(ln_1 of layer 0)
for each of the 12 layers:
    GEMM qkv ─► split_qkv_cache (q out; k, v into the KV cache) ─► attention from the cache
         prefill step: naive attention (scores ─► softmax ─► P·V)
         decode step : decode_attention (one query per sequence)
    GEMM attn-proj ─► residual_bias_layernorm(ln_2)
    GEMM fc ─► bias_gelu ─► GEMM mlp-proj ─► residual_bias_layernorm(next ln_1, or ln_f)
gather_rows (each sequence's last token; prefill only) ─► GEMM LM head (FP32 output)
─► argmax (greedy) or copy logits to the CPU sampler
```

That is 2 + 12 × 11 + 1 + 2 = **at least 137 kernel launches per greedy prefill step** (the last
two are the gather and the argmax) and 2 + 12 × 9 + 1 + 1 = **at least 112 per greedy decode
step** (one attention kernel instead of three, no gather), whatever the number of tokens (cuBLAS
may use more than one kernel for a GEMM). At batch 1 each launch costs a few
microseconds of overhead, which is why CUDA Graphs (plan §23) matter later.

## Kernel reference

### `f32_to_f16_kernel` — weight conversion (load time only)
| | |
|---|---|
| File | `csrc/kernels/convert.cu` |
| Computes | `out[i] = half(in[i])`, round-to-nearest |
| Launch | 256 threads/block, grid = min(⌈n/256⌉, 65535), **grid-stride loop** so any `n` works |
| Layout | flat arrays |
| Bytes moved | 4n read + 2n written |
| Used by | `load_gpt2_weights`: file → pinned host buffer → GPU (F32) → this kernel → FP16 |
| Tested by | `Weights.LoadsGPT2AndMatchesFile` (5 values vs the file) |

### `embedding_kernel` — token + position embedding (plan §9.1)
| | |
|---|---|
| File | `csrc/kernels/embedding.cu` |
| Computes | `out[t, :] = wte[ids[t], :] + wpe[pos[t], :]` |
| Launch | one thread per **pair** of values (`half2`), 256 threads/block, grid = ⌈N·C/2 / 256⌉ |
| Layout | `ids`, `pos`: int32 `[N]`; `wte [V, C]`, `wpe [1024, C]`, `out [N, C]`. Requires even `C` |
| Bytes moved | 2·N·C·2 read + N·C·2 written (≈ 4.6 KB per token) |
| Notes | `half2` halves the number of load instructions; the sum is done with `__hadd2` |
| Tested by | `Embedding.MatchesCpuReference`, `Embedding.MatchesHuggingFace` (cosine 1.0000000) |

### `layernorm_kernel` — LayerNorm (plan §9.2)
| | |
|---|---|
| File | `csrc/kernels/layernorm.cu` |
| Computes | `out = (x − mean) / sqrt(var + eps) · γ + β` per row, eps = 1e-5 |
| Launch | **one warp (32 threads) per row**, 8 rows per 256-thread block, grid = ⌈rows/8⌉ |
| Versions (Day 10) | **fast** `layernorm_vec_kernel<C>` for C ∈ {256, 512, 768, 1024} with all pointers 16-byte aligned (always true in the model): every access is a 16-byte load/store of 8 halves; lane l handles columns `[8l, 8l+8)`, `[256+8l, …)`, …, so one warp instruction moves 512 contiguous bytes; `C` is a template parameter so all loops unroll. **generic** `layernorm_kernel`: any C ≤ 1024, one half per access (other widths, misaligned pointers) |
| Layout | `x, out [rows, C]`, `γ, β [C]`; `C ≤ 1024`; `out` must not alias `x` |
| Bytes moved | rows·C·2 read + rows·C·2 written (+ γ, β, cached) |
| Measured | fast path 153 GB/s = copy speed (generic version: 53 GB/s; the runtime-length loop kept the per-lane array out of registers) |
| Notes | Each lane keeps its `C/32` values (24 for GPT-2) **in registers**, so `x` is read once. **Two-pass** statistics (mean, then Σ(x−mean)²) in FP32: stable even when the mean is large, unlike the one-pass Σx² − (Σx)² formula. Sums are combined with `__shfl_xor_sync` warp shuffles, no shared memory |
| Used for | layer 0's `ln_1` only; every other LayerNorm is fused (next kernel) |
| Tested by | `LayerNorm.MatchesCpuReference` (6 row counts × 7 widths: 256/512/768/1024 take the fast path, 32/64/1000 the generic one), `MisalignedPointersFallBack`, `StableWithLargeMean`, `MatchesHuggingFaceLayer0` |

### `residual_bias_layernorm_kernel` — fused residual + bias + LayerNorm (plan §9.2)
| | |
|---|---|
| File | `csrc/kernels/layernorm.cu` |
| Computes | `x ← x + delta + bias` (in place), then `ln_out = LayerNorm(x)` |
| Launch | same as `layernorm_kernel`: one warp per row; same fast (16-byte, templated on C) and generic versions |
| Layout | `x, delta, ln_out [rows, C]`, `bias, γ, β [C]` |
| Bytes moved | 2·rows·C·2 read + 2·rows·C·2 written |
| Why fused | Unfused this is 3 kernels (bias add, residual add, LayerNorm) and 2 extra round trips of the residual stream through memory. It runs twice per layer: after the attention projection (with `ln_2`) and after the MLP projection (with the **next** layer's `ln_1`, or `ln_f` after layer 11) |
| Measured | fast path 155 GB/s = copy speed (generic version: 73 GB/s) |
| Notes | LayerNorm statistics use the FP32 sum *before* rounding x to FP16 |
| Tested by | `LayerNorm.ResidualBiasMatchesCpu` (widths 64 … 1024 through both versions; checks both outputs; the residual must match bit-for-bit) |

### `bias_add_kernel` / `bias_gelu_kernel` (plan §9.3)
| | |
|---|---|
| File | `csrc/kernels/bias_act.cu` |
| Computes | `x[r, c] += b[c]`  /  `x[r, c] = GELU(x[r, c] + b[c])` |
| GELU | tanh approximation, identical to HF's `gelu_new`: `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`. With `--use_fast_math`, `tanhf` uses the hardware approximation (≈ 2⁻¹¹ relative error, below FP16 resolution) |
| Launch | one thread per `half2`, 256 threads/block. Requires even `C` |
| Layout | `x [rows, C]` in place, `b [C]` |
| Bytes moved | rows·C·2 read + rows·C·2 written |
| Used for | `bias_gelu` after the MLP `fc` GEMM (`C = 3072`). `bias_add` is kept for later use and tests |
| Tested by | `BiasAct.BiasAddMatchesCpu`, `BiasGeluMatchesCpu`, `GeluSpecialValues` (e.g. GELU(1) ≈ 0.8412) |

### `split_qkv_kernel` — QKV split + bias + q scaling (plan §9.4, Day 5 version)
| | |
|---|---|
| File | `csrc/kernels/qkv_split_cache.cu` |
| Computes | from `qkv [N, 3C]` (GEMM output, no bias): `q = (qkv[:, 0:C] + b_q) · 1/√D`, `k = qkv[:, C:2C] + b_k`, `v = qkv[:, 2C:3C] + b_v` |
| Launch | one thread per output element (`N·C`), 256 threads/block |
| Layout | `q, k, v [N, H, D]`. `[N, C]` and `[N, H, D]` share the same flat index since `C = H·D` (head `h` = channels `h·64 … h·64+63`, HF's split order) |
| Bytes moved | N·3C·2 read + N·3C·2 written |
| Notes | Pre-scaling q here means attention never multiplies by 1/√D. Since Day 8 the model uses `split_qkv_cache_kernel` (below); this version is kept for the tests |
| Tested by | `SplitQKV.MatchesCpu` |

### `split_qkv_cache_kernel` — QKV split + bias + KV-cache write (plan §9.4, Day 8)
| | |
|---|---|
| File | `csrc/kernels/qkv_split_cache.cu` |
| Computes | the same q, k, v as above; q goes to `q [N, H, D]`, k and v go **straight into the KV cache** |
| Launch | one thread per `(token, channel)` (`N·C`), 256 threads/block |
| Layout | cache (one layer): `k_cache, v_cache [num_slots][H][max_seq][D]`; token `t` goes to slot `tok_slot[t]`, position `tok_pos[t]` (device `int32 [N]` arrays), so one launch can serve tokens of many sequences (Day 20) |
| Bytes moved | N·3C·2 read + N·3C·2 written (same as the Day 5 version, just scattered into the cache) |
| Notes | The cache is written **before** attention, so attention always reads keys/values from the cache: prefill and decode share one layout. Writes of one `(slot, head, pos)` row are 64 contiguous halves |
| Tested by | `SplitQKVCache.WritesQAndCacheAtSlotAndPosition` (5 tokens of 3 sequences at mixed positions; every other cache entry must stay untouched) |

### Naive causal attention: `attn_scores` → `attn_softmax` → `attn_pv` (plan §9.5)
| | |
|---|---|
| File | `csrc/kernels/attention_naive.cu` (two launch functions, three kernels) |
| Computes | per head, for T queries at positions `start … start+T−1` and `Tk = start + T` keys: `S = q·kᵀ` (q pre-scaled), `S[i, j] = −∞` for `j > start + i` (causal mask), `P = softmax(S)` row-wise, `out = P·v` |
| Launch | **scores:** one thread per `(h, i, j)`, H·T·Tk threads. **softmax:** one warp per row `(h, i)`, in place, max-subtracted (`exp(s − max)` cannot overflow). **P·V:** one thread per `(i, h, d)` |
| Layout | `q, out [T, H, D]` for **one** sequence; `scores`: FP32 scratch `[H, T, Tk]`. Keys/values are addressed through two strides, so the same kernels read either layout: `launch_attention_naive` — separate `k, v [T, H, D]` (Day 5, start = 0); `launch_attention_naive_cache` — one slot of the KV cache `[slot][H][max_seq][D]` (Day 8, used by the model) |
| Bytes moved | O(H·T·Tk): at T = 1024 the score matrix alone is 48 MB, written and re-read several times |
| Why naive | Simplest correct version. Kept permanently as the **reference** that the tiled online-softmax kernel (Day 15) and decode kernel (Day 9) are tested against |
| Notes | Masked positions are never loaded, so cache positions ≥ Tk (stale data from a finished sequence, or never written) are never read. The cache tests fill them with NaN to prove it |
| Tested by | `AttentionNaive.MatchesCpu` (T = 1, 5, 64), `MatchesCpuEdgeSizes` (2, 31, 32, 33, 100 and tiny heads), `FirstTokenSeesOnlyItself`, the whole-layer `Layer0.MatchesHuggingFaceBlock0`; from the cache: `AttentionNaiveCache.PrefillMatchesCpu` (T = 1 … 100), `ContinuationMatchesCpu` (start > 0, incl. T = 1 at the last position of a slot), `BitIdenticalToPlainLayout` |

### `decode_attention_kernel` — one query per sequence (plan §9.7, Day 9)
| | |
|---|---|
| File | `csrc/kernels/attention_decode.cu` |
| Computes | for each sequence b and head h: `s_j = q·k_j` for the `T = seq_len[b]` cached keys of slot `seq_slot[b]`, `p = softmax(s)`, `out = Σ_j p_j·v_j`. No mask: the single query is the newest token and may see every key |
| Launch | grid `(H, B)`, 128 threads per block (one block per head and sequence). Scores: thread t takes keys t, t+128, …, kept in shared memory (`T ≤ max_seq` floats, 4 KB at 1024). Block max / sum reductions (warp shuffles + shared memory). Output: 128/D groups of D threads split the keys; thread `(g, d)` reads `V[j][d]`, so each V row is one coalesced read; groups are added in shared memory |
| Layout | `q, out [B, H, D]`; cache (one layer) `[num_slots][H][max_seq][D]`; `seq_slot, seq_len`: device `int32 [B]`; `D ≤ 128` |
| Bytes moved | 2·T·D·2 per (sequence, head): all cached keys and values once. 3 MB per layer at T = 1024 |
| Cost | O(T) per new token instead of re-running O(T²) attention over the whole sequence |
| Measured (Day 9, RTX 3050, B = 1) | a whole decode step takes 2.4 ms at length 2 and 4.6 ms at length 1024. The extra ~2.2 ms is this kernel (~180 µs per layer at T = 1024), about 10× slower than the memory bandwidth allows: with B = 1 there are only 12 blocks for 20 SMs. Fixes to measure later: split-K "flash-decoding" (§9.7 stretch), vectorized and coalesced key loads |
| Tested by | `DecodeAttention.MatchesCpu` (T = 1, 31, 32, 33, 500, 1023, 1024), `BatchOfDifferentLengths` (5 sequences, lengths 1 … 1024, shuffled slots), `OtherHeadDims` (D = 8, 48, 128), `RejectsUnsupportedShapes`; every unread cache entry is NaN. Model level: `test_decode.py` (decode logits vs full forward; KV-cached greedy = recompute greedy on all 10 prompts). `compute-sanitizer` racecheck / synccheck / initcheck: 0 errors |

### `gather_rows_kernel` — last token of each sequence (plan §8.2, Day 11)
| | |
|---|---|
| File | `csrc/kernels/sampling.cu` |
| Computes | `dst[b, :] = src[idx[b], :]` with `idx[b]` = the last token of sequence b in the step |
| Launch | one thread per `half2` (B·C/2 threads), 256 per block |
| Why | the LM head then runs on B rows instead of every prompt token: 486 µs instead of 3,235 µs for a 512-token prompt. Decode steps skip it (every token is already the last of its sequence) |
| Tested by | `GatherRows.CopiesTheChosenRows`; model level through every prefill test (`test_forward_logits_matches_debug` compares the gathered row with the all-positions LM head) |

### `argmax_kernel` — greedy next token (plan §9.9, Day 11)
| | |
|---|---|
| File | `csrc/kernels/sampling.cu` |
| Computes | `out[b]` = index of the largest logit in row b of `logits [B, V]` (FP32); exact ties → lowest index, like `torch.argmax`; a row of all −inf → 0 |
| Launch | one 512-thread block per row: strided scan keeping (max, index), warp-shuffle reduction of the pair, then across the 16 warps through shared memory |
| Bytes moved | B·V·4 read, B·4 written; only B int32s are copied back to the CPU instead of B × 200 KB |
| Measured | GPU argmax + copy: 43 µs (B = 1), 99 µs (B = 32) vs 130 µs / 3.3 ms for copying the logits and scanning on the CPU (`results/sampling.md`) |
| Tested by | `Argmax.MatchesCpu` (V = 1 … 50,257), `TiesEdgesAndInfinities`, `RejectsEmptyVocab`; model level: KV-cached greedy (GPU argmax) = recompute reference (CPU argmax) on all 10 prompts. Sanitizer racecheck/synccheck/initcheck: 0 errors |

## GEMMs (cuBLAS, plan §8.3)

Not custom kernels, but they do ~all of the FLOPs, so they belong here. `csrc/runtime/gemm.cpp`,
all `cublasGemmEx` with FP16 inputs and `CUBLAS_COMPUTE_32F` accumulation.

| Wrapper | Computes | Used for | Row-major trick |
|---|---|---|---|
| `gemm_xw(X, W → Y)` | `Y[M, out] = X[M, in] · W[in, out]` | QKV, attention proj, MLP fc, MLP proj | HF Conv1D weights are `[in, out]`; cuBLAS (column-major) computes `Yᵀ = Wᵀ·Xᵀ` with no transposes |
| `gemm_x_wT(X, Wt → Y)` FP16 out | `Y[M, N] = X[M, K] · Wtᵀ`, `Wt` stored `[N, K]` | (tests) | `OP_T` on `Wt` |
| `gemm_x_wT(X, Wt → Y)` **FP32 out** | same, output `float` | **LM head**: `logits = ln_f(x) · wteᵀ` | Logits ≈ −100, where FP16 steps are 0.0625: enough to turn a near-tie into a tie and flip greedy argmax, so the LM head writes FP32 |

GPT-2's GEMM shapes per layer: QKV `[N, 768] × [768, 2304]`, attention projection
`[N, 768] × [768, 768]`, MLP fc `[N, 768] × [768, 3072]`, MLP projection `[N, 3072] × [3072, 768]`;
LM head `[1, 768] × [768, 50257]` (last position only: for a 155-token prompt that's 155× less
work than computing every position).

Tested by `Gemm.XW_OddShapes` / `XWt_OddShapes` (6 deliberately odd shapes such as 3×5×7 that expose
any transposition mistake), `XW_GPT2Shapes`, `XWt_LMHeadShape`, `XWt_Fp32OutLMHead`.

## Coming next

| Day | Kernel | Change |
|---|---|---|
| 15–16 | `prefill_attention` | FlashAttention-style tiled online softmax, replaces the naive path |
| 17–18 | `matmul_custom` | K1 naive → K5 register-blocked (→ K6 tensor cores), benchmarked against cuBLAS |
