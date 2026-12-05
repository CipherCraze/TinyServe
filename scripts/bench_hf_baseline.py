"""Hugging Face Transformers baseline for the TinyServe benchmarks (plan §16.3).

Usage (in .venv-ref, which has torch + transformers):
    .venv-ref\\Scripts\\python scripts/bench_hf_baseline.py

GPT2LMHeadModel in FP16 on CUDA with its KV cache, greedy, the same prompts and token counts as
scripts/bench_e2e.py (shared through bench_common.py). Two systems are written to the CSV:

  hf_fp16           A manual loop, as in the plan: one forward over the prompt (with
                    logits_to_keep=1, so only the last position's logits are computed, like
                    TinyServe), then one forward per new token reusing the returned cache.
                    TTFT ends when the first token is on the CPU (.item()). The decode loop keeps
                    the tokens on the GPU and synchronizes only at the end, so the CPU can queue
                    work ahead of the GPU: HF's best case. (TinyServe synchronizes every step to
                    hand each token to the CPU, so this comparison is conservative for TinyServe.)
  hf_fp16_generate  model.generate(max_new_tokens=128, min_new_tokens=128, do_sample=False):
                    HF's own generation loop, end-to-end time only.

Peak memory: device free memory before loading minus the lowest free memory seen (cudaMemGetInfo
via torch.cuda.mem_get_info), the same measurement as bench_e2e.py. It includes memory PyTorch's
caching allocator keeps reserved.
"""

import argparse
import time

import bench_common as bc
import torch
import transformers
from transformers import GPT2LMHeadModel


def sync_ms(t0: float) -> float:
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0)


@torch.inference_mode()
def generate_manual(model, prompt: torch.Tensor, n_new: int):
    """Returns (tokens, ttft_ms, decode_ms)."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    first = nxt.item()  # the first token is on the CPU: TTFT
    t1 = time.perf_counter()
    cache, toks = out.cache, [nxt]
    for _ in range(n_new - 1):
        out = model(input_ids=nxt, cache=cache, use_cache=True)
        cache = out.cache
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        toks.append(nxt)
    decode_ms = sync_ms(t1)
    tokens = [first] + (torch.cat(toks[1:], dim=1)[0].tolist() if n_new > 1 else [])
    return tokens, 1000 * (t1 - t0), decode_ms


@torch.inference_mode()
def generate_hf(model, prompt: torch.Tensor, n_new: int) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.generate(
        prompt,
        max_new_tokens=n_new,
        min_new_tokens=n_new,
        do_sample=False,
        pad_token_id=model.config.eos_token_id,
    )
    return sync_ms(t0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    bc.add_cli_args(ap)
    pin = bc.pin_cpus(ap.parse_args().cpu_affinity)
    dev = torch.device("cuda")
    torch.cuda.init()
    env = bc.environment(cuda=f"{torch.version.cuda} (PyTorch {torch.__version__})")
    free_before = torch.cuda.mem_get_info()[0]
    model = GPT2LMHeadModel.from_pretrained(bc.WEIGHTS_DIR, dtype=torch.float16).to(dev).eval()
    attn = getattr(model.config, "_attn_implementation", "?")
    versions = f"transformers {transformers.__version__}, attention {attn}; {pin}"
    min_free = torch.cuda.mem_get_info()[0]

    def track_memory():
        nonlocal min_free
        min_free = min(min_free, torch.cuda.mem_get_info()[0])

    n = bc.DECODE_NEW_TOKENS
    prompt = torch.tensor([bc.DECODE_PROMPT], device=dev)
    for _ in range(bc.WARMUP):
        generate_manual(model, prompt, n)
    ttft, decode, total = [], [], []
    tokens = None
    for _ in range(bc.RUNS):
        tokens, a, b = generate_manual(model, prompt, n)
        ttft.append(a)
        decode.append(b)
        total.append(a + b)
        track_memory()
    tpot = [d / (n - 1) for d in decode]
    scen = "decode_b1"
    notes = f"prompt {len(bc.DECODE_PROMPT)} tokens, {n} new, greedy, batch 1; {versions}"
    rows = [
        bc.row(scen, "ttft", "ms", ttft, notes),
        bc.row(scen, "tpot", "ms", tpot, notes),
        bc.rate_row(scen, "decode_tok_s", n - 1, decode, notes),
        bc.rate_row(scen, "e2e_tok_s", n, total, notes),
    ]
    print(
        f"decode_b1: TTFT {sorted(ttft)[len(ttft) // 2]:.2f} ms, TPOT {sorted(tpot)[len(tpot) // 2]:.3f} ms"
    )
    print(f"  first tokens: {tokens[:16]}")

    for T in bc.PREFILL_LENGTHS:
        p = torch.tensor([bc.prefill_prompt(T)], device=dev)
        for _ in range(bc.WARMUP):
            generate_manual(model, p, 1)
        times = []
        for _ in range(bc.RUNS):
            times.append(generate_manual(model, p, 1)[1])
            track_memory()
        scen, tnotes = f"prefill_{T}", f"{T}-token prompt, first token, batch 1; {versions}"
        rows += [
            bc.row(scen, "ttft", "ms", times, tnotes),
            bc.rate_row(scen, "prefill_tok_s", T, times, tnotes),
        ]
        print(f"prefill_{T}: TTFT {sorted(times)[len(times) // 2]:.2f} ms")

    peak_mb = (free_before - min_free) / 2**20
    rows.append(
        bc.row(
            "memory",
            "peak_gpu_memory",
            "MB",
            [peak_mb],
            f"weights + cache + PyTorch caching allocator, cudaMemGetInfo; {versions}",
        )
    )
    print(f"peak GPU memory: {peak_mb:.0f} MB")
    bc.write_rows("hf_fp16", rows, env)

    # HF's own generate() loop, end to end.
    for _ in range(bc.WARMUP):
        generate_hf(model, prompt, n)
    e2e = [generate_hf(model, prompt, n) for _ in range(bc.RUNS)]
    gnotes = f"model.generate(), prompt {len(bc.DECODE_PROMPT)} tokens, {n} new, greedy; {versions}"
    bc.write_rows("hf_fp16_generate", [bc.rate_row("decode_b1", "e2e_tok_s", n, e2e, gnotes)], env)
    print(f"generate(): {sorted(e2e)[len(e2e) // 2]:.1f} ms for {n} tokens")


if __name__ == "__main__":
    main()
