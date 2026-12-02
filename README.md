# TinyServe ⚡ — LLM inference from scratch in C++/CUDA

TinyServe runs GPT-2 (124M) with hand-written CUDA kernels, a KV cache,
FlashAttention-style tiled attention, and continuous batching behind a streaming HTTP API.

> **Status: Week 1, Day 6 of 28. GPT-2 runs end to end.** All 12 layers run on our own CUDA
> kernels (+ cuBLAS GEMMs) and match Hugging Face layer by layer on 10 prompts, about as closely
> as PyTorch's own FP16 mode; greedy text matches HF on 9/10 prompts (the 10th is a 0.0001
> near-tie). No KV cache yet, so it's slow: that's Days 8–9. Performance numbers come later.

**Highlights** (NVIDIA T4, FP16): *to be measured*

## Architecture

See [docs/design.md](docs/design.md).

## Results

*Coming in Week 2 onwards.*

## Quickstart

```bash
git clone … && cd tinyserve
pip install -r requirements-dev.txt
python scripts/download_weights.py
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/device_info
./build/tinyserve_tests
pytest            # Python tests vs Hugging Face (needs scripts/dump_reference.py first)
```

Windows: see [docs/setup_windows.md](docs/setup_windows.md).

## How it works

- Progress, day by day → [docs/progress.md](docs/progress.md)
- Design decisions → [docs/design.md](docs/design.md)
- Kernels → [docs/kernels.md](docs/kernels.md)
- Profiling → docs/profiling.md *(Day 12)*

## Limitations & what production engines do differently

Fixed-slot KV cache instead of PagedAttention, no chunked prefill, GPT-2 only.

## Acknowledgements

llm.c (Karpathy), FlashAttention papers, Simon Boehm's matmul blog, vLLM/Orca papers.
