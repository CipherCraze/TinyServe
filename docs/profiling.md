# TinyServe — Profiling

> Status: **v0** (Day 12): first Nsight Systems pass on the development laptop (RTX 3050 6 GB
> Laptop GPU, sm_86, Windows/WDDM). The Nsight Compute per-kernel table and the roofline come on
> Day 19, numbers on the T4/L4 later. All numbers here are from the local GPU.

## How to reproduce

```bash
# 1. Profile batch-1 greedy decoding (128 tokens) and a 512-token prefill.
nsys profile --trace=cuda,nvtx,cublas -o results/nsys_decode_b1 \
    build/generate_cli --max-tokens 128 --no-eos --quiet --warmup 1 --repeat 1
nsys profile --trace=cuda,nvtx,cublas -o results/nsys_prefill_512 \
    build/generate_cli --prompt-len 512 --max-tokens 1 --quiet --warmup 1 --repeat 5
# 2. Export to SQLite and summarize (tables below, timeline images).
nsys export --type sqlite -o results/nsys_decode_b1.sqlite results/nsys_decode_b1.nsys-rep
python scripts/analyze_nsys.py results/nsys_decode_b1.sqlite --phase decode \
    --timeline results/profile_decode_step.png
python scripts/analyze_nsys.py results/nsys_prefill_512.sqlite --phase prefill \
    --timeline results/profile_prefill_512.png
```

(`--trace=osrt` from plan §15.1 is Linux-only; on Windows `cublas` is traced instead. The
`.nsys-rep` / `.sqlite` files are git-ignored; open a `.nsys-rep` in the Nsight Systems GUI to
browse the full timeline.)

**NVTX ranges** (`csrc/include/tinyserve/nvtx.h`) label the timeline: `generate` (one timed
run), `prefill` / `decode` (one engine step), `upload metadata`, `embedding`, `layer_0` …
`layer_11` each containing `attention` and `mlp`, `lm_head`, `wait for GPU` (the CPU waiting for
the step's GPU work; until Day 14 followed by a separate `argmax + copy`), `sample (CPU)`. Without a profiler they cost nothing measurable (decode
speed 403–413 tokens/s with and without them).

`scripts/analyze_nsys.py` cuts the timed run into steps (decode: from one step to the next, i.e.
one generated token), measures how much of each step the GPU is busy (union of kernels, copies and
memsets), and attributes every kernel to a model operation through the NVTX range of the CUDA call
that launched it (GEMMs by their order: QKV → attention projection, fc → MLP projection).

## Baseline: batch-1 greedy generation

`build/generate_cli --prompt-len N --max-tokens 64 --no-eos --repeat 5` (median, no profiler;
[`results/baseline_b1.csv`](../results/baseline_b1.csv)):

| prompt length | time to first token | decode | decode speed |
|---:|---:|---:|---:|
| 16 | 2.6 ms | 2.56 ms/token | **391 tokens/s** |
| 128 | 5.4 ms | 2.57 ms/token | 390 tokens/s |
| 256 | 14.3 ms | 2.84 ms/token | 352 tokens/s |
| 512 | 44.9 ms | 3.40 ms/token | 294 tokens/s |
| 768 | 96.0 ms | 3.92 ms/token | 255 tokens/s |
| 896 | 128.1 ms | 4.21 ms/token | 237 tokens/s |

Time to first token grows roughly with the square of the prompt length (naive attention, see
prefill below); decode gets slower with context because decode attention reads more cached keys.

**The ceiling for batch-1 decode:** every token must read all weights once: ~123.5M parameters ×
2 bytes ≈ 247 MB (the 12 layers' matrices + `wte` for the LM head). At this GPU's copy speed of
150 GB/s that takes at least **1.65 ms, ≈ 600 tokens/s**. We are at 2.56 ms (65% of the ceiling).

## Decode step, batch 1 (128 tokens after a 9-token prompt)

![One decode step](../results/profile_decode_step.png)

*Rendered by `scripts/analyze_nsys.py` from the profile: the median of 127 decode steps. Top rows:
NVTX ranges on the CPU; then the GPU kernels, coloured by model operation; white = GPU idle.*

| per step (median of 127) | value |
|---|---:|
| wall time (under the profiler) | 2,540 µs (394 tokens/s; 2,420–2,480 µs without the profiler) |
| GPU busy | 2,118 µs = **83%** |
| GPU idle | 422 µs = **17%** |
| kernel launches | **136** |
| memcpy / memset | 6 / 12 |
| CUDA API calls (runtime + driver) | 495 |
| CPU: issuing all of the step's work | 1,272 µs |
| CPU: then waiting for the GPU | 1,179 µs |

Time per operation:

| operation | µs per token | % of GPU time | kernels per token |
|---|---:|---:|---:|
| LM head GEMM | 480.0 | 22.7% | 1 |
| MLP fc GEMM | 443.2 | 21.0% | 12 |
| MLP proj GEMM (+ split-K reduce 23.8) | 421.8 | 19.9% | 24 |
| QKV GEMM (+ split-K reduce 49.5) | 341.5 | 16.1% | 24 |
| decode_attention | 203.2 | 9.6% | 12 |
| attn proj GEMM | 127.1 | 6.0% | 12 |
| residual + LayerNorm | 46.8 | 2.2% | 24 |
| bias + GELU | 20.0 | 0.9% | 12 |
| split_qkv_cache | 17.6 | 0.8% | 12 |
| argmax | 7.6 | 0.4% | 1 |
| LayerNorm (layer 0), embedding | 3.3 | 0.2% | 2 |
| **all kernels** | **2,112** | 100% | **136** |

**Top 5 kernels in decode:**

| # | kernel (cuBLAS picks these) | used for | µs per token | % of GPU time |
|---:|---|---|---:|---:|
| 1 | `cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_64x64_32x6_nn_align8>` | MLP fc, attn proj GEMMs | 570.3 | 27.0% |
| 2 | `gemv2T_kernel_val` | LM head | 480.0 | 22.7% |
| 3 | `cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x16_128x2_nn_align8>` | MLP proj GEMM | 398.0 | 18.8% |
| 4 | `internal::gemvx::kernel` | QKV GEMM | 292.0 | 13.8% |
| 5 | `decode_attention_kernel` (ours) | attention | 203.2 | 9.6% |

**Where the 2,540 µs of a decode step go:**

| | µs | what it is |
|---|---:|---|
| reading the weights at copy speed | ~1,650 | unavoidable at batch 1 (the ceiling above) |
| GEMMs slower than copy speed | ~160 | the GEMMs + LM head move 247 MB in 1,813 µs = 136 GB/s, **91% of copy speed**: already close |
| decode attention | 203 | only 12 blocks at batch 1 (Day 9 finding); grows with context |
| our other kernels | ~95 | LayerNorms, GELU, QKV split, argmax, embedding: all at copy speed (Day 10) |
| **GPU idle** | **~420** | see below |

**What the timeline shows:**

1. **Decode is memory-bound on the weights.** 85% of GPU time is cuBLAS streaming the weight
   matrices (and `wte` for the LM head) at ~91% of copy speed. Making single GEMMs faster can gain
   little; the real lever is **batching** (Day 20): B sequences share one read of the weights, so
   up to ~B× the tokens per second for almost the same step time.
2. **The GPU is idle 17% of each step (~420 µs).** The CPU issues work fast enough (1.27 ms of
   issuing for 2.1 ms of GPU work), so the GPU is never starved for long. Measured gaps between
   GPU operations, per token (median over 126 steps):

   | cause | µs per token |
   |---|---:|
   | ~150 small gaps between back-to-back kernels (median 1.6 µs each: the GPU's own launch overhead) | ~250 |
   | end of step: `run()` synchronizes the device, *then* launches `argmax` (59 µs), then the result copy (35 µs) | ~94 |
   | start of step: 5 separate small synchronous metadata uploads | ~30 |
   | before the first and after the last GPU work of the step | ~20 |

   Fixes to try, biggest first: **CUDA Graphs** (replay the whole step's ~136 kernels as one
   launch; plan §23, Day 26 candidate), launching `argmax` before synchronizing (one sync per step
   instead of two), and one packed metadata upload (plan §8.1). The last two were done on Day 14
   (see below).
3. **cuBLAS adds hidden work at M = 1.** For the QKV and MLP-projection GEMMs it chooses split-K
   kernels: 24 extra reduce kernels and 12 `cudaMemsetAsync` per token (~73 µs), and it checks the
   stream's graph-capture state 192 times per token (`cuStreamGetCaptureInfo`). Worth comparing
   against a hand-written GEMV in the Day 17–18 matmul experiment.
4. **LM head = 23% of a decode step**: one `[1, 768] × [768, 50257]` GEMV reading the 77 MB `wte`
   at 161 GB/s, as fast as the memory allows. Again, only batching reduces it per token.

## Prefill, 512-token prompt

![One 512-token prefill](../results/profile_prefill_512.png)

*Median of 5 prefills. Orange = naive attention. The CPU issues all 12 layers in ~2 ms and then
waits; the long CPU range before "wait for GPU" is the `lm_head` range blocking on a
`cudaMemcpy` (the gather indices), which waits for all earlier GPU work.*

| per step (median of 5) | value |
|---|---:|
| wall time (under the profiler) | 54.4 ms (44.9 ms without the profiler) |
| GPU busy | **99%** |
| kernel launches | 137 |

**Top 5 kernels in prefill (T = 512):**

| # | kernel | used for | ms per prefill | % of GPU time |
|---:|---|---|---:|---:|
| 1 | `attn_scores_kernel` (ours) | naive attention: Q·Kᵀ | 37.76 | **72.7%** |
| 2 | `attn_pv_kernel` (ours) | naive attention: P·V | 4.77 | 9.2% |
| 3 | `ampere_fp16_s1688gemm_fp16_128x128_ldg8_f2f_nn` | MLP fc, QKV GEMMs | 3.39 | 6.5% |
| 4 | `sm80_xmma_gemm_f16f16_f16f32_f32_nn_n_tilesize192x128x32_…` | MLP proj, attn proj GEMMs | 2.75 | 5.3% |
| 5 | `attn_softmax_kernel` (ours) | naive attention: softmax | 1.53 | 3.0% |

**What it shows:** the naive attention is **85% of a 512-token prefill** (44.1 of 52.0 ms of
kernel time; `attn_scores` alone 3.1 ms per layer: one thread per score, each re-reading a query
and a key row, and the full 12 × 512 × 512 score matrix goes through memory several times). All
GEMMs together are 12%. This is the target of the tiled FlashAttention-style prefill kernel
(Days 15–16); the time to first token should drop by several times once it lands.

## Day 14 follow-up: one upload and one wait per step

Two of the fixes listed above were small enough to do right away:

- **One metadata upload.** The step's token ids, positions, KV slots and per-sequence data are
  written into one pinned (page-locked) host buffer and sent with a single `cudaMemcpyAsync`,
  instead of 5–6 separate blocking copies (one of them in the middle of prefill).
- **One wait per step.** `run()` no longer synchronizes the device: `argmax` is queued straight
  after the LM head, and the only wait is the blocking copy of the result to the CPU (NVTX
  `wait for GPU`).

The same decode profile (median of 127 steps) before and after:

| per step | Day 12 | Day 14 |
|---|---:|---:|
| GPU idle | 422 µs (17%) | **353 µs (14%)** |
| memcpy per step | 6 | **2** |
| CPU: issuing the step's work | 1,272 µs | **1,104 µs** |
| wall time (under the profiler) | 2,540 µs | 2,503 µs |

**Result: ~70 µs less GPU idle per token, but no measurable speed-up without the profiler**:
alternating the old and new `generate_cli` 3 times each (pinned to the P-cores, 10 runs each)
gave 2.38–2.42 ms/token before and 2.38–2.43 after. 70 µs is ~3% of a step, about as much as
kernel times vary between runs. The remaining idle time is the ~150 gaps between back-to-back
kernels, which only CUDA Graphs (Day 26 candidate) remove.

## Profiler overhead

Under `nsys` a decode step took 2,540 µs vs 2,420–2,480 µs without it (~3–5%), and the 512-token
prefill 54.4 ms vs 44.9 ms. Relative numbers (percentages, which kernel dominates) are what the
profile is for; absolute speeds come from runs without the profiler.

## Next profiling passes

- Day 13: HF baseline vs TinyServe with the same prompts (`docs/benchmarks.md`). ✅
- Day 14: one metadata upload + one wait per step (above). ✅
- Day 16: `ncu` on prefill attention v1 vs v2 (registers, occupancy).
- Day 19: `ncu --set full` on every kernel + the roofline plot.
- Day 20: the same decode profile at B = 1 … 32 (how much of the step batching makes "free").
