# TinyServe ⚡ — LLM inference from scratch in C++/CUDA

TinyServe runs GPT-2 (124M) with hand-written CUDA kernels, a KV cache,
FlashAttention-style tiled attention, and continuous batching behind a streaming HTTP API.

> **Status: Week 2 done (Day 14 of 28).** GPT-2 runs on our own CUDA kernels (+ cuBLAS GEMMs)
> and matches Hugging Face layer by layer. Generation uses a KV cache and an O(length) decode
> attention kernel; greedy decoding and seeded temperature / top-k / top-p sampling work.
> `compute-sanitizer` finds 0 errors (C++ tests under memcheck, racecheck, synccheck and
> initcheck; the Python model tests under memcheck).
> Next: FlashAttention-style prefill (Days 15–16), batched decode and continuous batching.

**Highlights** (so far on the development laptop, RTX 3050 6 GB Laptop GPU, FP16, batch 1;
cloud T4/L4 numbers come later):

- **4.5× faster decoding than Hugging Face Transformers**: 410 vs 90 tokens/s (2.44 vs 11.07 ms
  per token), same greedy output.
- **2–5× faster time to first token** for prompts up to 128 tokens.
- **Less GPU memory**: 360 vs 394 MB.
- Not yet: long prompts. HF's fused attention is 3–6× faster at 512–1024 tokens than our
  Week-1 naive attention; the tiled prefill kernel (Days 15–16) targets exactly that.

## Architecture

See [docs/design.md](docs/design.md).

## Results

Full table, methodology and limitations: [docs/benchmarks.md](docs/benchmarks.md). Where the
time goes (Nsight Systems timelines, top kernels): [docs/profiling.md](docs/profiling.md).

| batch 1, RTX 3050 Laptop | HF Transformers FP16 | TinyServe |
|---|---:|---:|
| decode tokens/s (128 new tokens) | 90 | **410** |
| time to first token, 9-token prompt | 11.3 ms | **2.4 ms** |
| time to first token, 512-token prompt | **14.2 ms** | 45.4 ms |
| peak GPU memory | 394 MB | **360 MB** |

## Quickstart

```bash
git clone … && cd tinyserve
pip install -r requirements-dev.txt
python scripts/download_weights.py
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/device_info
./build/tinyserve_tests
pytest            # Python tests vs Hugging Face (needs scripts/dump_reference.py first)

# Generate 30 tokens after "The quick brown fox" (GPT-2 token ids) and print the speed
./build/generate_cli --ids 464,2068,7586,21831 --max-tokens 30
```

Windows: see [docs/setup_windows.md](docs/setup_windows.md).

## How it works

- Progress, day by day → [docs/progress.md](docs/progress.md)
- Design decisions → [docs/design.md](docs/design.md)
- Kernels → [docs/kernels.md](docs/kernels.md)
- Profiling → [docs/profiling.md](docs/profiling.md)
- Benchmarks vs Hugging Face → [docs/benchmarks.md](docs/benchmarks.md)

## Limitations & what production engines do differently

Fixed-slot KV cache instead of PagedAttention, no chunked prefill, GPT-2 only.

## Acknowledgements

llm.c (Karpathy), FlashAttention papers, Simon Boehm's matmul blog, vLLM/Orca papers.
