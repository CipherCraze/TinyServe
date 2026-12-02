# TinyServe ⚡ — LLM inference from scratch in C++/CUDA

TinyServe runs GPT-2 (124M) with hand-written CUDA kernels, a KV cache,
FlashAttention-style tiled attention, and continuous batching behind a streaming HTTP API.

> **Status: Week 1 in progress.** Build system, core runtime (tensor view, device arena) and the
> safetensors weight loader are in place. No inference yet. Results below will be filled in with
> real measurements.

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
```

Windows: see [docs/setup_windows.md](docs/setup_windows.md).

## How it works

- Design decisions → [docs/design.md](docs/design.md)
- Kernels → docs/kernels.md *(Day 7)*
- Profiling → docs/profiling.md *(Day 12)*

## Limitations & what production engines do differently

Fixed-slot KV cache instead of PagedAttention, no chunked prefill, GPT-2 only.

## Acknowledgements

llm.c (Karpathy), FlashAttention papers, Simon Boehm's matmul blog, vLLM/Orca papers.
