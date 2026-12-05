# TinyServe — Progress

Day-by-day progress against the 4-week build plan (28 working days + a preparation day).
✅ done and verified · 🟡 partly done · ☐ not started. Section numbers (§) refer to the build
plan; see [design.md](design.md) for the architecture and decisions.

## Milestones

> **Overall (updated 2026-12-06):** Days 0–14 done (except the GCP quota request + background reading). **Week 2 complete.** **Milestones 1–3 reached: GPT-2 matches HF; KV-cached decoding matches recompute; first profiling + baseline numbers.** On schedule.
> 63/63 C++ tests + 38/38 Python tests pass, sanitizer-clean. TinyServe 4.5× faster than HF at batch-1 decode and now uses less memory (360 vs 394 MB); HF still faster on long-prompt prefill (`docs/benchmarks.md`). **Next: Day 15** — tiled prefill attention v1 (tag `milestone-2-kvcache` first).

| Milestone | Target day | Status |
|---|---|---|
| Correct forward pass matches HF | Day 6 | ✅ 2026-12-03 |
| KV cache + decode matches recompute | Day 9 | ✅ 2026-12-05 |
| First profiling + baseline numbers | Day 13 | ✅ 2026-12-05 |
| Tiled prefill attention passes all lengths | Day 15 | ☐ |
| Matmul experiment table | Day 18 | ☐ |
| Roofline write-up | Day 19 | ☐ |
| Batched decode = sequential output | Day 20 | ☐ |
| Streaming server with continuous batching | Day 23 | ☐ |
| Load-test plots | Day 25 | ☐ |
| v0.1.0 released, README + blog + video | Day 28 | ☐ |

## Day-by-day

Days 7, 14, 21 and 28 are buffer/write-up days.

### Day 0: Preparation (before the break, or the first evening)

- [ ] Create the GCP project, **request T4 (and L4) GPU quota**, set a budget alert. *(pending; not needed until Day 12: the local RTX 3050 is used until then)*
- [x] Create the GitHub repo with LICENSE (MIT/Apache-2.0), `.gitignore`, the directory skeleton from §5. *(github.com/CipherCraze/TinyServe)*
- [ ] Read: Karpathy's `llm.c` forward functions, the online softmax paper, Simon Boehm's matmul blog (skim).
- [x] Write `docs/design.md` v0: goals, non-goals, architecture diagram (copy §4). *(committed in d5436c1)*

**Done when:** quota requested, repo exists, design doc v0 committed.
> **Status (2026-12-02):** 🟡 repo + design doc done; GCP quota pending.

### Week 1: A correct forward pass

**Day 1: Build system and utilities**
- [x] `CMakeLists.txt`, `cuda_utils.h`, `DeviceArena`, `TensorView`.
- [x] A `device_info` tool printing GPU name, SM count, memory, compute capability. *(RTX 3050 Laptop, sm_86, 20 SMs, 6 GB, ~168 GB/s)*
- [x] CI workflow building in the `nvidia/cuda` container. *(✅ green again since 64f4f79; it was red on 067b8ca because a test helper `random_data` clashed with Linux's `struct random_data`; renamed)*
- [x] ~~If quota isn't ready: develop in Colab/Kaggle~~ *(not needed: local GPU. Build uses CUDA 13.2 + MSVC 14.50, see docs/setup_windows.md)*

**Done when:** `cmake --build` succeeds locally and in CI; `device_info` runs on a GPU.
> **Status (2026-12-03):** ✅ done — local build ✅, `device_info` ✅, CI ✅ (green on b800dcd).

**Day 2: Weights**
- [x] `scripts/download_weights.py` (`huggingface_hub.hf_hub_download("openai-community/gpt2", "model.safetensors")`).
- [x] Safetensors parser, F32 → F16 conversion kernel, `GPT2Weights` struct populated.
- [x] Assert parameter count = 124,439,808. Spot-check a few values against PyTorch. *(✅ 124,439,808; 5 values checked vs the file + `scripts/inspect_weights.py`)*

**Done when:** a test loads the weights and verifies the count plus 5 sampled values.
> **Status (2026-12-02):** ✅ done — `Weights.LoadsGPT2AndMatchesFile` passes.

**Day 3: Reference dumps + first kernels**
- [x] `scripts/dump_reference.py` (hooks, 10 prompts, FP32 and FP16 dumps). *(+ greedy 32 tokens and top-2 logit gaps per prompt, for Day 6)*
- [x] C++ helper to load `.bin` + `.json` dumps. *(`ref_dump.cpp`, incl. cosine / rel_max comparison)*
- [x] Embedding kernel and plain LayerNorm kernel, each with a GoogleTest vs a CPU reference. *(✅ embedding cosine 1.0000000 on p0; also all 10 prompts, and embedding→LN vs HF ln_1)*

**Done when:** embedding output matches HF's `wte + wpe` for prompt 0 (cosine ≥ 0.9999).
> **Status (2026-12-02):** ✅ done — cosine 1.0000000.

**Day 4: GEMMs and elementwise kernels**
- [x] Row-major `gemm_xw` and `gemm_x_wT` wrappers plus tests on odd shapes. *(✅ 6 odd shapes + all GPT-2 shapes incl. LM head)*
- [x] `bias_add`, `bias_gelu`, `residual_bias_layernorm` kernels plus tests.

**Done when:** all kernel tests pass; the GEMM wrappers are verified on at least 3 odd shapes.
> **Status (2026-12-03):** ✅ done. Note: intermittent wrong GPU results + 2 TDR resets seen once; 23+ clean runs since (GPU overclock now off). See docs/setup_windows.md.

**Day 5: Naive attention**
- [x] `split_qkv` (no cache yet: write q, k, v into separate [N, H, D] buffers).
- [x] Naive causal attention (scores → masked softmax → ·V) plus a test vs CPU for T ∈ {1, 5, 64}. *(✅ also T ∈ {2, 31, 32, 33, 100}; bonus: full layer 0 matches HF block_0 on all 10 prompts)*

**Done when:** the attention test passes.
> **Status (2026-12-03):** ✅ done — 28/28 tests pass (8/8 repeat runs).

**Day 6: Full forward pass (no KV cache)**
- [x] Wire up `GPT2Model::forward` for a single sequence using the naive path. *(`model.cpp`; LM head on last position only, FP32 logits)*
- [x] pybind11 `forward_logits(ids)`; `tests/python/test_layers_vs_hf.py`. *(also `forward_debug`, `generate_greedy`; pybind11 v2.13.6 for Python 3.13)*
- [x] Greedy generation by recomputing the full prefix each step (slow but correct).

**Done when:** per-layer tolerances (§14.3) pass and greedy tokens match HF on ≥ 9/10 prompts.
> **Status (2026-12-03):** ✅ done — all 16 activations × 10 prompts pass (cosine ≥ 0.99998 everywhere; error ≈ PyTorch FP16's own).
> Greedy: **9/10** match HF FP32; p8 flips at step 13 where HF's top-2 gap is 0.0001 (near-tie). For comparison, HF's own FP16 run matches its FP32 run on only 8/10.
> Found + fixed: the first reference dump was corrupted (NaN, garbage logits) by the unstable-GPU episode → `dump_reference.py` now refuses NaN/inf and requires two identical runs.

**Day 7: Buffer + documentation**
> **Status (2026-12-03):** ✅ done — cleanup + `docs/kernels.md`; 30/30 C++ + 14/14 Python tests pass; tagged `milestone-1-correct` (999e15b), CI green.
- [x] Fix anything left over. Clean up the code and add comments. *(weight loader no longer leaks GPU memory if loading fails; tests share one helper header; CI runs the CPU-only `*Rejects*` tests too and uses current GitHub actions; checked that every GPU test skips cleanly without a GPU)*
- [x] `docs/kernels.md` v0 (what each kernel does, launch config, layout). *(+ bytes moved, tests, where each runs in the forward pass: ≥ 135 launches per pass)*
- [x] First commit tagged `milestone-1-correct`. *(tag on 999e15b, pushed; CI green)*

### Week 2: KV cache, decode path, fused kernels, first profiling

**Day 8: KV cache**
- [x] `KVCache` allocation; `SlotAllocator`; `split_qkv_cache_kernel` writing into the cache. *(`kv_cache.h/.cpp`: one `cudaMalloc`, layout `[slot][H][max_seq][D]`, 36 KB/token, 8 slots by default; tests: CPU-only `SlotAllocator.*` + `KVCache.RejectsBadShape` (run in CI), `SplitQKVCache` checks every cache entry)*
- [x] Rewrite the naive attention to read K/V from the cache layout. *(same kernels, K/V read through strides; queries can start at any position → `GPT2Model::forward_cached(slot, start_pos, ids)`; tests vs CPU with every unread cache entry set to NaN, incl. T = 1 continuation = a decode step)*

**Done when:** prefill-from-cache gives the same logits as Day 6.
> **Status (2026-12-05):** ✅ done — logits **bit-identical** to Day 6 on all 10 prompts (and identical greedy tokens). Feeding a prompt in chunks / one token at a time through the cache matches the one-pass logits within FP16 noise (max |diff| ≤ 0.45, same size as PyTorch's own FP16-vs-FP32 error); a slot holding the wrong history is off by ~12. 40/40 C++ + 22/22 Python tests pass (3/3 repeat runs); `compute-sanitizer` memcheck: 0 errors.

**Day 9: Decode path**
- [x] `BatchPlan` for decode (one token, position = cur_len). *(`batch_plan.h/.cpp` as in §8.1, with `prefill()` / `decode()` builders and `validate_plan()` (duplicate slots, positions past the slot, bad ids, inconsistent offsets): CPU-only `BatchPlan.*` tests, added to CI; the model now runs any plan via `GPT2Model::forward(plan)`)*
- [x] `decode_attention` kernel (§9.7) plus a test vs CPU for T ∈ {1, 31, 32, 33, 500, 1023}. *(✅ those + 1024, a batch of 5 sequences with different lengths/slots, head dims 8/48/128; unread cache = NaN; sanitizer racecheck/synccheck/initcheck/memcheck: 0 errors)*
- [x] Generation loop: one prefill, then N decode steps. *(`generate_greedy` now KV-cached; the Day 6 loop is kept as `generate_greedy_recompute`)*

**Done when:** KV-cached greedy output exactly matches the Day 6 recompute output on all 10 prompts.
> **Status (2026-12-05):** ✅ done — identical tokens on **all 10/10** prompts (32 tokens each; also at 200 and 500 tokens). Still 9/10 vs HF FP32 (p8 near-tie, as on Day 6). Each decode step's logits match a full forward pass within FP16 noise. 47/47 C++ + 28/28 Python tests pass (3/3 repeat runs).
> Speed (local RTX 3050, rough; real numbers on Day 12–13): KV cache vs recompute 1.1× faster at 32 new tokens, 2.2× at 200, **4.1× at 500**. A decode step costs 2.4 ms at length 2 but 4.6 ms at length 1024: decode attention with B = 1 (12 blocks) is ~10× below memory bandwidth → profile on Day 12, split-K decode later.

**Day 10: Kernel fusion and vectorization**
- [x] `half2` loads in LayerNorm, GELU and embedding; template on C. *(embedding + GELU already used `half2` and already ran at copy speed, so unchanged. LayerNorm + fused residual LayerNorm: 16-byte loads (8 halves) and `C` as a template parameter (256/512/768/1024), generic fallback for other widths or misaligned pointers; new tests for both paths)*
- [x] Use `residual_bias_layernorm` everywhere (§8.2). *(confirmed: already done on Day 6; the only plain LayerNorm is layer 0's `ln_1`, which has no residual before it)*
- [x] `bench_kernels`: report achieved GB/s for each kernel before and after. *(`csrc/tools/bench_kernels.cu` + `scripts/bench_table.py`; measured before changing anything)*

**Done when:** before/after GB/s table committed to `results/`.
> **Status (2026-12-05):** ✅ done — `results/bench_kernels.md` (+ before/after CSVs). At N = 8192 rows: **LayerNorm 53 → 153 GB/s (2.9× faster), residual LayerNorm 73 → 155 GB/s (2.1×)**; every elementwise kernel now runs at device-copy speed (150 GB/s, 90% of the 168 GB/s peak). Batch-1 decode barely changes (launch-bound at N = 1); the gain is for prompts and batches. 48/48 C++ + 28/28 Python tests pass (3/3 runs); `compute-sanitizer` memcheck + initcheck: 0 errors.
> Also: the KV-cache/decode accuracy tests now compare against HF FP32 (within 2× PyTorch FP16's error) instead of against our own full pass, which has its own FP16 noise and made one check fail by chance after the LayerNorm change.

**Day 11: LM-head optimization and sampling**
- [x] Gather last tokens before the LM head. *(`gather_rows` kernel; the LM head runs on B rows: 486 µs instead of 3,235 µs for a 512-token prompt)*
- [x] (Try) pad vocab to 50,304; measure. *(measured in `bench_kernels`: no gain at M ≤ 32 rows, 1.27–1.35× only at M = 128–512, which the gathered LM head never uses → not adopted; `results/sampling.md`)*
- [x] `argmax_kernel`; CPU temperature/top-k/top-p sampling with per-request seeds. *(`sampling.cu` argmax: 3× faster at B = 1, 34× at B = 32 than copying logits to the CPU. `sampler.h/.cpp`: HF order, `mt19937_64` + own uniform so results match across compilers, ties by token id; CPU-only `Sampler.*` tests added to CI, incl. pinned tokens for one seed and a brute-force check of the fast top-p)*

**Done when:** seeded sampling is reproducible; greedy uses the GPU argmax.
> **Status (2026-12-05):** ✅ done — same seed → same tokens (all 4 sampling modes, also after other generations in between); greedy `generate` uses the GPU argmax and still equals the CPU-argmax recompute reference on 10/10 prompts (and now matches HF on 10/10: p8's 0.0001 near-tie tipped the other way). 63/63 C++ + 35/35 Python tests pass (3/3 runs); sanitizers 0 errors.
> CPU sampling cost at B = 32 (plan §11 question, real GPT-2 logits): 7–9 ms with top-k, 14–19 ms temperature only, 43–47 ms top-p only → would dominate a batched decode step; the case for GPU sampling (stretch). Fixed on the way, each measured: denormal `exp()` results (5× faster temperature sampling), recomputed weights, heap selection instead of `nth_element` (3× faster top-k). Details: `results/sampling.md`.

**Day 12: First profiling pass**
- [x] NVTX ranges per layer and phase. *(`nvtx.h` RAII helper, NVTX 3 header-only; ranges per step (prefill/decode), metadata upload, embedding, each layer with attention + mlp inside, lm_head, wait for GPU, argmax; no measurable cost without a profiler; `-DTINYSERVE_NVTX=OFF` removes them)*
- [x] `nsys` timeline for batch-1 decode; count kernel launches per token; measure GPU idle %. *(new `generate_cli` (plan §15.1) + `scripts/analyze_nsys.py`: **136 kernel launches per token, GPU idle 17%** (~420 µs/token: ~250 µs from ~150 gaps of ~1.6 µs between kernels, ~94 µs from two syncs around argmax, ~30 µs from 5 metadata uploads). Also a 512-token prefill profile)*
- [x] Record baseline batch-1 decode tok/s. *(**391 tokens/s** (2.56 ms/token) at short context, down to 237 tokens/s at ~900 tokens; time to first token 2.6 ms (16 tokens) to 128 ms (896); `results/baseline_b1.csv`)*

**Done when:** `docs/profiling.md` has the first timeline screenshot and a "top 5 kernels" table.
> **Status (2026-12-05):** ✅ done — `docs/profiling.md` with timeline images of a decode step and a 512-token prefill (rendered from the profile data by `analyze_nsys.py`; the `.nsys-rep` files open in the Nsight Systems GUI for a live screenshot) and top-5 kernel tables for decode and prefill.
> Findings: decode is weight-bandwidth-bound: the GEMMs + LM head stream the 247 MB of weights at 91% of copy speed (ceiling ≈ 600 tokens/s; we are at 65% of it) → batching (Day 20) is the big lever; the LM head alone is 23% of a decode step. Prefill at T = 512 is **85% naive attention** (`attn_scores` alone 73%) → Days 15–16. The remaining 17% GPU idle in decode is mostly per-kernel launch gaps → CUDA Graphs candidate (Day 26). cuBLAS split-K adds 24 kernels + 12 memsets per token at M = 1.

**Day 13: HF baseline and first comparison**
- [x] `scripts/bench_hf_baseline.py` and `scripts/bench_e2e.py` (same prompts and settings). *(scenarios shared through `bench_common.py`: 5 warm-up + 10 runs, median + p90, environment in every CSV row; HF = `GPT2LMHeadModel` FP16 + KV cache + `logits_to_keep=1`, manual loop without per-step sync (HF's best case) and `model.generate()`; new bindings `prefill_greedy` / `decode_greedy` / `gpu_memory_info` / `device_info`, tested)*
- [x] First comparison table (batch 1 decode, prefill T = 512). *(`scripts/bench_report.py`; also prefill 128 / 1024 and peak memory)*

**Done when:** `results/bench_v1.csv` plus a draft table in `docs/benchmarks.md`.
> **Status (2026-12-05):** ✅ done — batch-1 decode **401 vs 90 tokens/s: 4.4× faster than HF** (4.1× in a second full run), TTFT 2–5× better for short prompts; same greedy tokens. **HF wins long prompts** (TTFT 14 vs 45 ms at 512, 27 vs 169 ms at 1024: its fused SDPA attention vs our naive attention → Days 15–16) and **memory** (394 vs 556 MB: a 196 MiB all-positions logits buffer only used by debug/test paths → to allocate lazily later). Profiled HF too: its GPU is busy only 27% of a decode step (2.39 ms of work, 260 kernels) vs TinyServe's 83% (2.11 ms, 136 kernels).
> Found on the way: results varied ±40% because Windows sometimes runs the benchmark on the i7-13650HX's E-cores (decode 4.2–4.3 vs 2.4–2.5 ms/token on P-cores); both scripts now take `--cpu-affinity` (results use P-cores `FFF` for both systems). 63/63 C++ + 37/37 Python tests pass.

**Day 14: Buffer + write-up**
- [x] Catch up. Run `compute-sanitizer` over the test suite and fix any issues. *(C++ suite (63 tests): memcheck, racecheck, synccheck, initcheck: **0 errors**; Python model tests (prefill, decode, sampling, the new lazy buffer) under memcheck: **0 errors**. Nothing to fix. Catch-up from the Day 12–13 findings: **one packed metadata upload per step** (pinned host buffer, one `cudaMemcpyAsync` instead of 5–6 blocking copies), **one wait per step** (argmax queued before the only blocking copy), **196 MiB all-positions logits buffer allocated on first use** (new test). README, `benchmarks.md`, `profiling.md`, `design.md` updated)*
- [ ] Tag `milestone-2-kvcache`. *(after the Day 14 commit: `git tag milestone-2-kvcache` + `git push origin milestone-2-kvcache`)*

**Done when:** the test suite is sanitizer-clean and the milestone is tagged.
> **Status (2026-12-06):** ✅ done (tag pending) — sanitizers clean; 63/63 C++ + 38/38 Python tests pass. **Peak GPU memory 556 → 360 MB, now below HF (394 MB).** Decode profile: GPU idle 422 → 353 µs per token (17% → 14%), 6 → 2 copies per step, but no measurable speed change without the profiler (2.38–2.42 vs 2.38–2.43 ms/token, alternating old/new builds pinned to the P-cores): 70 µs is within run-to-run noise; the rest of the idle time is launch gaps → CUDA Graphs (Day 26). Re-run benchmark: decode 410 vs HF 90 tokens/s (4.5×).

### Week 3: Fast attention, custom matmul, roofline, batched decode

**Day 15: Prefill attention v1**
- [ ] Implement §9.6 v1; test against naive attention for T ∈ {1, 7, 31, 32, 33, 64, 65, 255, 513, 1024}.
- [ ] Support multiple sequences per launch (`blockIdx.z`).

**Done when:** all lengths pass; v1 is faster than naive at T = 512 (record by how much).

**Day 16: Prefill attention v2**
- [ ] Apply at least two optimizations from §9.6 (per-tile rescale, several threads per row, mask skipping).
- [ ] Use `ncu` to check registers, spills and occupancy for v1 vs v2.

**Done when:** a v1 vs v2 vs naive timing table for T ∈ {128, 256, 512, 1024}.

**Day 17: Custom matmul K1–K3**
- [ ] `bench_matmul.cu` harness checking correctness vs cuBLAS (max relative error) and reporting TFLOPS.
- [ ] Implement K1 naive, K2 coalesced, K3 shared-memory tiled.

**Done when:** a table for GPT-2 shapes (§9.8) with K1–K3 vs cuBLAS.

**Day 18: Custom matmul K4–K5 (K6 stretch)**
- [ ] 1D and 2D register blocking, vectorized loads.
- [ ] (Stretch) WMMA tensor-core kernel.
- [ ] Decide: keep cuBLAS in the production path (expected) and explain why in the docs.

**Done when:** the final matmul table plus a chart (`results/matmul.png`).

**Day 19: Roofline analysis**
- [ ] `ncu --set full` on all custom kernels plus cuBLAS GEMMs at M ∈ {1, 32, 512}.
- [ ] Compute arithmetic intensity; build the roofline plot (`plot_results.py`).
- [ ] Write the "decode is memory-bound, batching is nearly free" explanation with your numbers.

**Done when:** the roofline plot and the per-kernel table (§15.2) are in `docs/profiling.md`.

**Day 20: Batched decode**
- [ ] Decode B sequences with **different lengths** in one forward pass (per-sequence `seq_len`, slot, position).
- [ ] Test: generate 8 prompts batched vs one at a time → identical greedy tokens.
- [ ] Measure decode tok/s vs B ∈ {1, 2, 4, 8, 16, 32}.

**Done when:** batched output equals sequential output; a throughput-vs-batch chart.

**Day 21: Buffer + write-up**
- [ ] Draft the kernels section of `docs/blog_post.md`.
- [ ] Tag `milestone-3-kernels`.

### Week 4: Serving, load testing, deployment, polish

**Day 22: Engine and scheduler**
- [ ] `Request`, `Scheduler`, `Engine::{submit, cancel, step, stats}` as in §12.
- [ ] `IModel` interface plus `FakeModel`; scheduler unit tests (CPU, in CI).
- [ ] `generate_cli` using the engine with several concurrent requests.

**Done when:** scheduler tests pass in CI; the CLI runs 16 concurrent requests correctly.

**Day 23: Python bindings and server**
- [ ] pybind11 bindings with GIL release; FastAPI server (§13.2); incremental UTF-8 detokenization.
- [ ] `client.py` that prints the stream; server tests with a fake engine.
- [ ] Client disconnect → cancel → slot freed (verify with `/health` stats).

**Done when:** `curl -N` streams tokens; 10 parallel curls all complete; cancellation frees slots.

**Day 24: Observability and container**
- [ ] Prometheus metrics (§18), structured logs.
- [ ] Dockerfile; run the container on the VM with `--gpus all`.
- [ ] (Optional) docker-compose with Prometheus + Grafana.

**Done when:** the container serves requests on the VM; `/metrics` shows sensible values.

**Day 25: Load testing**
- [ ] `bench_serving.py` (open-loop Poisson).
- [ ] Rate sweep, batching ablation (max_running 1 / 8 / 32), prefill-interference experiment.
- [ ] Plots: throughput vs rate, TTFT p50/p99 vs rate, inter-token latency timeline.

**Done when:** three plots in `results/` with their CSVs.

**Day 26: Optimize what the load test revealed + deploy**
- [ ] Pick the biggest bottleneck you measured (for example CPU sampling cost, launch overhead, or prefill stalls) and improve it. CUDA Graphs for decode is a strong option (§23).
- [ ] Re-run the key benchmarks; record before/after.
- [ ] Deploy to Cloud Run GPU (or keep the VM demo plus a video).

**Done when:** the optimization delta is recorded; the demo is reachable or recorded.

**Day 27: Documentation and media**
- [ ] README (§25) with the results table, plots, architecture diagram, quickstart.
- [ ] Finalize `design.md`, `profiling.md`, `benchmarks.md`.
- [ ] Record a 2–3 minute demo video: architecture → streaming demo → load-test plot → roofline.
- [ ] Publish the blog post (Medium / Hashnode / dev.to / personal site) and a LinkedIn post.

**Done when:** a stranger could clone, build and reproduce one benchmark from the README alone.

**Day 28: Buffer and release**
- [ ] Fix any last issues; final `compute-sanitizer` run; tag `v0.1.0` with a release.
