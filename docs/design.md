# TinyServe — Design (v0)

> Status: **v0** (Day 0). Goals, non-goals, architecture and key decisions. Later versions add
> measured numbers and the trade-offs discovered while building.

## 1. What TinyServe is

A hand-written C++/CUDA inference engine that runs GPT-2 (124M) with custom kernels, a KV cache,
FlashAttention-style tiled attention and continuous batching behind a streaming HTTP API. Every
kernel is tested against PyTorch, profiled with Nsight and benchmarked against Hugging Face
Transformers.

## 2. Goals (MVP)

| # | Goal | Measurable "done" criterion |
|---|------|------------------------------|
| G1 | Correct GPT-2 124M inference in C++/CUDA | Per-layer hidden states match HF FP32 within tolerance. Greedy output tokens match HF for ≥32 tokens on 10 fixed prompts |
| G2 | FP16 weights and activations, FP32 accumulation | All GEMMs use FP16 inputs with FP32 compute. Model fits in ~250 MB of weights |
| G3 | KV cache with a separate decode path | Decoding one token costs O(context) attention, not O(context²) recompute |
| G4 | Custom kernels | Embedding, LayerNorm (fused with residual), bias+GELU, QKV split + cache write, prefill attention (tiled, online softmax), decode attention, argmax |
| G5 | Custom tiled matmul experiment | A GFLOPS comparison table vs cuBLAS for GPT-2's real GEMM shapes |
| G6 | Continuous batching | Requests join and leave the running batch between decode steps. Shown with a throughput vs concurrency curve |
| G7 | Streaming HTTP API | `POST /v1/generate` streams tokens over Server-Sent Events. `/health` and `/metrics` exist |
| G8 | Profiling story | Nsight Systems timeline plus Nsight Compute numbers per kernel, a roofline-style table, and before/after numbers for each optimization |
| G9 | Benchmarks | tokens/s, TTFT and p50/p99 latency vs a Hugging Face Transformers FP16 baseline, same hardware and prompts |
| G10 | Documentation | README with results, `docs/design.md`, `docs/profiling.md`, `docs/benchmarks.md`, demo video, blog post |

## 3. Non-goals

- Quantization (INT8/INT4), multi-GPU and tensor parallelism
- Models other than GPT-2
- PagedAttention (the MVP uses fixed per-slot KV memory)
- Training or backward passes
- Beating vLLM or TensorRT-LLM. The comparison that matters is against HF Transformers eager mode,
  plus a clear explanation of the remaining gap to production engines.

## 4. Architecture

```
                 ┌────────────────────────────────────────────────────────┐
  HTTP client ──►│  FastAPI server (Python, asyncio)                      │
  (curl / UI /   │   • POST /v1/generate  (SSE stream)                    │
   load tester)  │   • GET /health, GET /metrics (Prometheus)             │
                 │   • tiktoken GPT-2 tokenizer (encode/decode)           │
                 │   • per-request asyncio.Queue for streamed tokens      │
                 └──────────────┬─────────────────────────────────────────┘
                                │ submit(ids, params) / cancel(id)
                                ▼  (thread-safe, GIL released in step())
                 ┌────────────────────────────────────────────────────────┐
                 │  Engine thread (Python thread looping engine.step())   │
                 └──────────────┬─────────────────────────────────────────┘
                                │ pybind11
                                ▼
 ┌──────────────────────────────────────────────────────────────────────────┐
 │ C++ Engine (libtinyserve)                                                │
 │                                                                          │
 │  Scheduler ── waiting queue ── running set ── slot allocator ──┐         │
 │      │                                                         │         │
 │      ▼ builds a BatchPlan each step                            ▼         │
 │  Model::forward(BatchPlan) ───────────────────────────► KVCache (slots)  │
 │      │                                                                   │
 │      ├─ embedding kernel                                                 │
 │      ├─ 12 × [LN → GEMM(cuBLAS) → split/cache-write → attention          │
 │      │        → GEMM → residual+LN → GEMM → bias+GELU → GEMM → residual] │
 │      ├─ final LN (last token of each sequence only)                      │
 │      └─ LM-head GEMM → sampler (GPU argmax / CPU top-k/top-p)            │
 │                                                                          │
 │  Workspace arena (preallocated activations) · Weights (FP16, device)     │
 └──────────────────────────────────────────────────────────────────────────┘
```

### One engine step

1. **Scheduler** admits waiting requests into free KV slots (prefill phase) or, otherwise,
   decodes one token for every running sequence.
2. **Model** runs the forward pass over a flattened ("ragged") token list, with no padding.
3. The LM head runs **only on the last position of each sequence**.
4. **Sampler** picks one token per sequence.
5. **Scheduler** appends tokens, checks stop conditions (EOS, `max_tokens`, context limit,
   cancellation) and frees finished slots.
6. The step returns `(request_id, token_id, finished, finish_reason)` tuples to Python.

## 5. Key design decisions

| Decision | Choice | Reasoning | Alternative considered |
|---|---|---|---|
| Language split | C++/CUDA engine plus a Python server through pybind11 | Kernels need C++. Python is faster to write for HTTP, tokenizer and async code | Pure C++ with cpp-httplib |
| GEMMs | cuBLAS (`cublasGemmEx`, FP16 in, FP32 compute) in production; custom kernel as a benchmarked experiment | cuBLAS is near-optimal; the custom kernel shows understanding | cuBLASLt with fused epilogues (stretch) |
| Activation dtype | FP16 storage, FP32 accumulation inside kernels | Halves memory traffic | FP32 residual stream if accuracy tests fail |
| Tokenizer | `tiktoken` (`gpt2`) in Python | Byte-level BPE in C++ is a project of its own | C++ BPE port (stretch) |
| KV cache | Fixed slots: `max_slots × max_seq_len`, contiguous per slot | Simple, O(1) allocation | PagedAttention (stretch) |
| Batching | Iteration-level (continuous) batching; prefill and decode as separate phases | Easy to reason about and test | Chunked prefill (stretch) |
| Memory | One preallocated workspace arena; no `cudaMalloc` in the hot path | `cudaMalloc` is slow and synchronizing | A caching allocator |
| Streams | Single CUDA stream | Correctness first | Overlap copies/sampling on a second stream |

### Implemented so far

| Component | File | Notes |
|---|---|---|
| Error checks, timers, warp reductions | `csrc/include/tinyserve/cuda_utils.h` | `CUDA_CHECK`, `KERNEL_CHECK` (syncs when built with `TINYSERVE_DEBUG_SYNC`) |
| Tensor view | `csrc/include/tinyserve/tensor.h` | Non-owning pointer + dtype + shape |
| Workspace arena | `csrc/runtime/arena.cpp` | Bump allocator, 256-byte aligned |
| Safetensors reader | `csrc/runtime/safetensors.cpp` | Validates offsets and shape/size consistency |
| Weight loader | `csrc/runtime/weights.cpp` | F32 file → pinned host → GPU → FP16 kernel, one contiguous device allocation, checks every name and shape |
| Reference dumps | `scripts/dump_reference.py`, `csrc/runtime/ref_dump.cpp` | HF activations per layer (FP32 + FP16), greedy tokens, cosine / rel-max comparison |
| Embedding | `csrc/kernels/embedding.cu` | `wte[id] + wpe[pos]`, `half2` vectorized |
| LayerNorm (+ fused residual/bias) | `csrc/kernels/layernorm.cu` | One warp per row, values kept in registers, two-pass FP32 statistics |
| GEMM | `csrc/runtime/gemm.cpp` | Row-major wrappers over `cublasGemmEx` (FP16 in, FP32 compute) |
| Bias / bias+GELU | `csrc/kernels/bias_act.cu` | tanh-approximation GELU (`gelu_new`) |
| QKV split + KV-cache write | `csrc/kernels/qkv_split_cache.cu` | Adds bias, pre-scales q by 1/√D, writes k and v into the cache at `(slot, head, position)` |
| Naive attention | `csrc/kernels/attention_naive.cu` | Materializes H×T×Tk scores; reads keys/values from the KV cache; kept as the reference for the fast kernels |
| KV cache + slot allocator | `csrc/runtime/kv_cache.cpp` | One `cudaMalloc` for all layers, layout `[slot][H][max_seq][D]`; CPU free list with O(1) acquire/release; released slots are not cleared (attention never reads past a sequence's length) |
| Batch plan | `csrc/runtime/batch_plan.cpp` | What one step runs: flattened tokens + per-sequence (slot, start position, count). Validated on the CPU before anything reaches the GPU (duplicate slots, positions past the slot, bad token ids, ...) |
| Decode attention | `csrc/kernels/attention_decode.cu` | One query per sequence against its cached keys/values, grid (heads × sequences); O(length) per new token |
| GPT-2 model | `csrc/runtime/model.cpp` | 12 layers as in §8.2, driven by a `BatchPlan`; prefill steps use naive attention, decode steps use decode attention; one preallocated arena; LM head only on the last token of each sequence; **FP32 logits** (FP16 steps of 0.0625 at |logit|≈100 could turn near-ties into ties). Day 14: one asynchronous upload of the step's metadata (pinned host buffer) and one blocking wait per step, after the argmax; the all-positions logits buffer used only by debug/test calls is allocated on first use, not at startup |
| Profiling | `csrc/include/tinyserve/nvtx.h`, `csrc/tools/generate_cli.cpp`, `scripts/analyze_nsys.py` | NVTX ranges per step / layer / operation; a CLI that times prefill and decode separately; per-step GPU busy %, launches and time per operation from an Nsight Systems profile. Results: [profiling.md](profiling.md) |
| End-to-end benchmarks | `scripts/bench_e2e.py`, `scripts/bench_hf_baseline.py`, `scripts/bench_common.py`, `scripts/bench_report.py` | TinyServe vs Hugging Face FP16 with identical scenarios, CPU pinning, environment in every CSV row. Results: [benchmarks.md](benchmarks.md) |
| Kernel benchmarks | `csrc/tools/bench_kernels.cu`, `scripts/bench_table.py` | Time + achieved GB/s per kernel vs a device-to-device copy; before/after tables in `results/` |
| LM head, argmax | `csrc/kernels/sampling.cu` | Gathers each sequence's last token before the LM head; greedy argmax on the GPU (copies back B int32s). Vocab padding to 50,304 measured and not adopted (no gain at ≤ 32 rows, `results/sampling.md`) |
| Sampler | `csrc/runtime/sampler.cpp` | CPU temperature / top-k / top-p (HF order), per-request seed, reproducible across compilers (`mt19937_64` + own uniform, ties by token id). Heap-based top-m selection, denormal-free weights |
| Python bindings | `csrc/bindings/pybind_module.cpp` | `GPT2Model.forward_logits / forward_cached / decode / forward_debug / generate` (sampling) `/ generate_greedy` (KV-cached) `/ generate_greedy_recompute` (Day 6 reference), GIL released while the GPU works |

### Accuracy (Day 6)

Measured against HF FP32 on 10 prompts: cosine ≥ 0.99998 for every layer, and our max error is
about the same as PyTorch FP16's own (ratio ≈ 0.1–4.7×, median ≈ 1). In the last block GPT-2's
residual stream has a few very large outlier dimensions, so *any* FP16 engine, including
PyTorch's, exceeds a 1e-2 relative-max-error bound there; the tests therefore accept
"≤ 1e-2 OR ≤ 2× PyTorch-FP16 error" (plan §14.3, criterion 3). Greedy output matches HF FP32 on
9/10 prompts; the exception flips at a top-2 logit gap of 0.0001. HF's own FP16 run matches its
FP32 run on only 8/10.

## 6. Development hardware

| Machine | GPU | Arch | Used for |
|---|---|---|---|
| Local laptop | RTX 3050 Laptop, 6 GB, 20 SMs, ~168 GB/s (measured by `device_info`) | sm_86 | Weeks 1–2 development and tests |
| GCP spot VM | T4, 16 GB | sm_75 | Profiling and benchmarks |
| GCP VM | L4, 24 GB | sm_89 | Final benchmark numbers |

6 GB is enough for the weights (~249 MB) plus a reduced KV cache (e.g. 16 slots × 1024 tokens
≈ 0.6 GB). Published numbers come from the T4/L4, not the laptop.

## 7. Key numbers (GPT-2 small)

- FP16 weights: ~124.4M × 2 bytes ≈ **249 MB**
- KV cache per token: 2 × 12 × 768 × 2 bytes = **36 KB**; one 1024-token sequence ≈ **36 MB**
- Decode at batch 1 is **memory-bound**: each token reads all ~249 MB of weights.
