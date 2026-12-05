# Kernel bandwidth: before / after Day 10

Produced by `build/bench_kernels` (source: `csrc/tools/bench_kernels.cu`) on the development
laptop, then merged with:

```
bench_kernels --label before --csv results/bench_kernels_before.csv   # Day 9 kernels
bench_kernels --label after  --csv results/bench_kernels_after.csv    # Day 10 kernels
python scripts/bench_table.py results/bench_kernels_before.csv results/bench_kernels_after.csv
```

**How to read it.** These kernels do almost no math per byte, so the number that matters is the
achieved bandwidth: minimum bytes read + written ÷ time. The practical ceiling is a plain
device-to-device copy (150 GB/s here, 90% of the 168 GB/s theoretical peak). Each time is the
median of 9 measurements of back-to-back launches.

- **N = 8192** rows: each `[N, 768]` FP16 tensor is 12 MB, far bigger than the 1.5 MB L2, so this
  measures DRAM bandwidth. These rows are the comparison that counts.
- **N = 512** (a long prompt): partly served from L2.
- **N = 1** (one decode token): pure launch latency. These numbers move by ±10 µs from run to run
  on Windows (WDDM driver), so differences there are noise, e.g. `embedding` did not change on
  Day 10 at all.

| kernel | shape | before (µs) | before GB/s | after (µs) | after GB/s | speedup |
|---|---|---:|---:|---:|---:|---:|
| copy (cudaMemcpy D2D) | N=8192 | 167.2 | 150 | 167.1 | 151 | 1.00× |
| embedding | N=8192 | 248.6 | 152 | 247.8 | 153 | 1.00× |
| layernorm | N=8192 | 474.5 | 53 | 164.7 | 153 | 2.88× |
| residual_bias_layernorm | N=8192 | 689.4 | 73 | 324.6 | 155 | 2.12× |
| bias_gelu (C=3072) | N=8192 | 649.7 | 155 | 650.2 | 155 | 1.00× |
| split_qkv_cache | N=8192 | 486.7 | 155 | 486.1 | 155 | 1.00× |
| embedding | N=512 | 19.1 | 124 | 17.5 | 135 | 1.10× |
| layernorm | N=512 | 24.1 | 65 | 17.6 | 89 | 1.37× |
| residual_bias_layernorm | N=512 | 37.9 | 83 | 21.2 | 149 | 1.79× |
| bias_gelu (C=3072) | N=512 | 43.8 | 144 | 43.1 | 146 | 1.02× |
| split_qkv_cache | N=512 | 33.8 | 140 | 33.1 | 143 | 1.02× |
| embedding | N=1 | 18.9 | - | 10.1 | - | 1.87× |
| layernorm | N=1 | 19.8 | - | 14.7 | - | 1.35× |
| residual_bias_layernorm | N=1 | 19.3 | - | 18.7 | - | 1.03× |
| bias_gelu (C=3072) | N=1 | 14.4 | - | 14.9 | - | 0.97× |
| split_qkv_cache | N=1 | 14.2 | - | 13.8 | - | 1.03× |
| decode_attention (T=1024) | B=1 | 190.4 | 17 | 188.6 | 17 | 1.01× |
| decode_attention (T=1024) | B=8 | 331.2 | 76 | 330.8 | 76 | 1.00× |
| decode_attention (T=1024) | B=32 | 1044.7 | 96 | 1044.6 | 96 | 1.00× |

GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU. Theoretical peak 168 GB/s; measured device-to-device copy 150 GB/s.

## What changed on Day 10

| Kernel | Change | Result (N = 8192) |
|---|---|---|
| `layernorm` | 16-byte loads/stores (8 halves per access) and `C` as a template parameter (fast path for C ∈ {256, 512, 768, 1024}, generic fallback otherwise or if a pointer is not 16-byte aligned) | 53 → 153 GB/s, **2.9× faster**, now at copy speed |
| `residual_bias_layernorm` | same | 73 → 155 GB/s, **2.1× faster**, now at copy speed |
| `embedding`, `bias_gelu` | none: they already used `half2` (Days 3–4) and already ran at copy speed | unchanged |
| `split_qkv_cache` | none: already at copy speed | unchanged |

**Why the old LayerNorm was slow:** each lane read one 2-byte half per load, and because `C` was
a runtime value the loop could not be unrolled, so the per-lane value array `v[n]` (indexed by a
runtime counter) could not live in registers. With `C` known at compile time every loop unrolls,
`v` stays in registers, and each warp instruction moves 512 contiguous bytes.

**Effect on the whole model.** At batch 1 decode (N = 1) these kernels are limited by launch
latency, not bandwidth, so a decode step barely changed (2.36 → 2.29 ms at length 2). The gain
shows up where many rows are processed: long prompts (prefill) and, later, batched decode.

**Not addressed yet:** `decode_attention` at B = 1 reaches only 17 GB/s (11% of copy) because one
sequence launches just 12 blocks for 20 SMs. Plan: profile on Day 12, split-K decode later.
