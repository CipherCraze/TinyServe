"""Offline end-to-end benchmark of the TinyServe engine (plan §16.2).

Usage (with the _tinyserve module built for .venv-ref):
    .venv-ref\\Scripts\\python scripts/bench_e2e.py

Scenarios (shared with scripts/bench_hf_baseline.py through bench_common.py):
  decode_b1     9-token prompt, 128 new greedy tokens, batch 1:
                TTFT (prompt -> first token on the CPU), TPOT (mean time per later token),
                decode tokens/s = 1000 / TPOT, end-to-end tokens/s = 128 / total time.
  prefill_T     T-token prompt (T = 128, 512, 1024), batch 1: TTFT and prefill tokens/s = T / TTFT.
  memory        peak GPU memory used by the model: device free memory just before loading the
                weights minus the lowest free memory seen during all runs (cudaMemGetInfo).

The loop runs in Python, like the Hugging Face baseline's: one prefill step, then one decode step
per token. Every step synchronizes and copies the chosen token (4 bytes) to the CPU, because a
server needs each token to stream it. Engine settings: 1 KV-cache slot of 1024 positions.
Batched decode (B > 1) is measured once it is verified (Day 20).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import bench_common as bc

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = "tinyserve"


def import_engine():
    if os.name == "nt":  # extension DLLs (cudart, cublas) are not found through PATH
        cuda = os.environ.get("CUDA_PATH")
        dirs = [Path(cuda, "bin")] if cuda else []
        dirs += sorted(Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA").glob("v*/bin"))
        for d in dirs:
            for sub in (d, d / "x64"):
                if sub.is_dir():
                    os.add_dll_directory(str(sub))
    sys.path.insert(0, str(Path(os.environ.get("TINYSERVE_BUILD", ROOT / "build"))))
    import _tinyserve

    return _tinyserve


def generate(model, prompt, n_new):
    """Greedy generation of exactly n_new tokens. Returns (tokens, ttft_ms, decode_ms)."""
    t0 = time.perf_counter()
    tokens = [model.prefill_greedy(0, prompt)]
    t1 = time.perf_counter()
    for i in range(n_new - 1):
        # The newest token goes to position len(prompt) + i.
        tokens.append(model.decode_greedy([0], [len(prompt) + i], [tokens[-1]])[0])
    t2 = time.perf_counter()
    return tokens, 1000 * (t1 - t0), 1000 * (t2 - t1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    bc.add_cli_args(ap)
    pin = bc.pin_cpus(ap.parse_args().cpu_affinity)
    engine = import_engine()
    info = engine.device_info()
    env = bc.environment(cuda=f"{info['cuda_runtime']} (TinyServe build)")
    free_before, _ = engine.gpu_memory_info()  # after CUDA init, before the model
    model = engine.GPT2Model(str(bc.WEIGHTS_DIR / "model.safetensors"), max_tokens=1024, num_slots=1)
    min_free = engine.gpu_memory_info()[0]

    def track_memory():
        nonlocal min_free
        min_free = min(min_free, engine.gpu_memory_info()[0])

    rows = []
    # Batch-1 decode.
    n = bc.DECODE_NEW_TOKENS
    for _ in range(bc.WARMUP):
        generate(model, bc.DECODE_PROMPT, n)
    ttft, decode, total, tokens = [], [], [], None
    for _ in range(bc.RUNS):
        tokens, a, b = generate(model, bc.DECODE_PROMPT, n)
        ttft.append(a)
        decode.append(b)
        total.append(a + b)
        track_memory()
    tpot = [d / (n - 1) for d in decode]
    scen = "decode_b1"
    notes = f"prompt {len(bc.DECODE_PROMPT)} tokens, {n} new, greedy, batch 1; {pin}"
    rows += [
        bc.row(scen, "ttft", "ms", ttft, notes),
        bc.row(scen, "tpot", "ms", tpot, notes),
        bc.rate_row(scen, "decode_tok_s", n - 1, decode, notes),
        bc.rate_row(scen, "e2e_tok_s", n, total, notes),
    ]
    print(
        f"decode_b1: TTFT {sorted(ttft)[len(ttft) // 2]:.2f} ms, TPOT {sorted(tpot)[len(tpot) // 2]:.3f} ms"
    )
    print(f"  first tokens: {tokens[:16]}")

    # Prefill.
    for T in bc.PREFILL_LENGTHS:
        prompt = bc.prefill_prompt(T)
        for _ in range(bc.WARMUP):
            model.prefill_greedy(0, prompt)
        times = []
        for _ in range(bc.RUNS):
            t0 = time.perf_counter()
            model.prefill_greedy(0, prompt)
            times.append(1000 * (time.perf_counter() - t0))
            track_memory()
        scen, notes = f"prefill_{T}", f"{T}-token prompt, first token, batch 1; {pin}"
        rows += [
            bc.row(scen, "ttft", "ms", times, notes),
            bc.rate_row(scen, "prefill_tok_s", T, times, notes),
        ]
        print(f"prefill_{T}: TTFT {sorted(times)[len(times) // 2]:.2f} ms")

    peak_mb = (free_before - min_free) / 2**20
    rows.append(
        bc.row(
            "memory",
            "peak_gpu_memory",
            "MB",
            [peak_mb],
            f"weights + KV cache (1 slot x 1024) + workspace, measured with cudaMemGetInfo; {pin}",
        )
    )
    print(f"peak GPU memory: {peak_mb:.0f} MB")
    bc.write_rows(SYSTEM, rows, env)


if __name__ == "__main__":
    main()
