# Day 11: LM head, greedy argmax and sampling

Measured on the development laptop (RTX 3050 6 GB Laptop GPU, Windows) with
`build/bench_kernels --logits build/real_logits.bin` (raw data:
[`bench_kernels_day11.csv`](bench_kernels_day11.csv); real logits from
`scripts/dump_logits.py`). Times are medians of 9 measurements. CPU-side numbers on this laptop
drift by up to ~2× between runs (power and boost state), so they are given as ranges where
several runs were made.

## 1. Gather last tokens before the LM head

The LM head (`logits = hidden · wteᵀ`, a `[M, 768] × [768, 50257]` GEMM) now runs only on each
sequence's **last** token: prefill gathers those rows first (`gather_rows` kernel), decode steps
already have one token per sequence. For a 512-token prompt that is M = 1 instead of M = 512:

| LM-head rows (M) | time (µs) |
|---:|---:|
| 1 | 486 |
| 512 | 3235 |

So gathering saves ~2.7 ms per 512-token prompt. At M = 1 the LM head reads the whole 77 MB
`wte` at 159 GB/s (memory speed): ~0.5 ms, about 20% of a batch-1 decode step. Only batching
makes that cheaper per token.

## 2. Padding the vocabulary to 50,304 (= 786 × 64): not adopted

| M | V = 50,257 (µs) | V = 50,304 (µs) | gain |
|---:|---:|---:|---:|
| 1 | 486 | 487 | none |
| 8 | 501 | 504 | none |
| 32 | 547 | 541 | 1% |
| 128 | 937 | 737 | 1.27× |
| 512 | 3235 | 2393 | 1.35× |

Padding only helps when many rows get logits at once. Because of the gather, the engine's LM head
always has M = number of sequences in the step (≤ 32 slots), where padding gains nothing. It would
cost an extra 77 MB copy of `wte` (or a loader change) for no benefit, so V stays 50,257.

## 3. Greedy: argmax on the GPU

| | B = 1 | B = 32 |
|---|---:|---:|
| GPU `argmax` + copy B int32s back | 43 µs | 99 µs |
| copy B × 50,257 FP32 logits back + CPU argmax (before) | 130 µs | 3,341 µs |
| **speedup** | **3×** | **34×** |

The argmax kernel: one 512-thread block per row, strided scan, then warp-shuffle and
shared-memory reductions of (value, index) pairs; exact ties go to the lowest index, like
`torch.argmax`. Greedy generation with the GPU argmax produces exactly the same tokens as the
CPU-argmax recompute reference on all 10 prompts.

## 4. Sampling on the CPU (temperature, top-k, top-p)

Cost of drawing one token for each of **32 rows** (one batch-32 decode step), on real GPT-2
logits, excluding the logits copy (~3.3 ms for 32 rows, line above):

| mode | time for 32 rows | per row |
|---|---:|---:|
| temperature only | 14–19 ms | ~0.5 ms |
| top_k = 50 | 7–9 ms | ~0.25 ms |
| top_p = 0.9 | 43–47 ms | ~1.4 ms |
| top_k = 50, top_p = 0.9 | 8–9 ms | ~0.27 ms |

**Conclusion (the plan's question):** at B = 32 a decode step on the GPU takes a few ms, so CPU
sampling would dominate the step, especially with top-p alone. That is the case for moving
sampling to the GPU (plan §11 stretch). At B = 1 it is acceptable: generation runs at
~200–390 tokens/s depending on the mode, vs ~405 tokens/s greedy.

Three fixes made along the way, each measured:

1. **Denormals.** Real logits span ~100 units, so `exp(logit − max)` is below float's normal
   range for most of the vocabulary, and x86 CPUs process such denormal numbers ~100× slower.
   Weights below e⁻⁸⁰ (probability < 10⁻³⁴) are now exactly 0. Temperature sampling overhead at
   B = 1 went from 2.1 to 0.4 ms per token.
2. **Weights computed once.** The first version recomputed `exp()` in every top-p round.
3. **Heap selection instead of `std::nth_element`.** Finding the best m tokens with one pass and
   a heap of the m best so far (almost every token is rejected after one comparison) is ~3×
   faster for top-k on real logits; for very flat distributions (m > V/16) it falls back to
   `nth_element`. Compared A/B/C in the same session, alternating runs:

   | mode (32 rows, real logits) | heap + fallback (kept) | heap only | `nth_element` only |
   |---|---:|---:|---:|
   | top_k = 50 | 7.7–9.5 ms | 6.6–7.6 ms | 24–31 ms |
   | top_p = 0.9 | 43–47 ms | 42–54 ms | 59–72 ms |

**Reproducibility.** `std::mt19937_64` (output fixed by the C++ standard) with a per-request
seed; the uniform number is made from its bits directly because `std::uniform_real_distribution`
differs between compilers; candidates are ordered by (logit, token id). A test pins the exact
tokens for one seed, so CI (GCC, Linux) checks they match what MSVC produced.
