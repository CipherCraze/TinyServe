"""Print the TinyServe vs Hugging Face comparison table (plan §16.4) from results/bench_v1.csv.

Usage:
    python scripts/bench_report.py [results/bench_v1.csv]

Only measured numbers are printed; a scenario not measured yet says so. "Speedup" is how many
times faster (or smaller) TinyServe is; below 1x means Hugging Face is better there.
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(path: Path) -> None:
    with open(path, newline="", encoding="utf-8") as f:
        data = {(r["system"], r["scenario"], r["metric"]): r for r in csv.DictReader(f)}

    def get(system, scenario, metric):
        r = data.get((system, scenario, metric))
        return float(r["median"]) if r else None

    def fmt(v, digits):
        return "—" if v is None else f"{v:,.{digits}f}"

    # (label, scenario, metric, digits, higher_is_better, HF system)
    rows = [
        ("Decode tokens/s, batch 1, 128 new tokens", "decode_b1", "decode_tok_s", 0, True, "hf_fp16"),
        ("Time per output token, batch 1 (ms)", "decode_b1", "tpot", 2, False, "hf_fp16"),
        ("End-to-end tokens/s, batch 1 (incl. prefill)", "decode_b1", "e2e_tok_s", 0, True, "hf_fp16"),
        ("… vs HF `model.generate()`", "decode_b1", "e2e_tok_s", 0, True, "hf_fp16_generate"),
        ("TTFT, prompt 9, batch 1 (ms)", "decode_b1", "ttft", 2, False, "hf_fp16"),
        ("TTFT, prompt 128 (ms)", "prefill_128", "ttft", 1, False, "hf_fp16"),
        ("TTFT, prompt 512 (ms)", "prefill_512", "ttft", 1, False, "hf_fp16"),
        ("TTFT, prompt 1024 (ms)", "prefill_1024", "ttft", 1, False, "hf_fp16"),
        ("Prefill tokens/s, T = 512", "prefill_512", "prefill_tok_s", 0, True, "hf_fp16"),
        ("Peak GPU memory (MB)", "memory", "peak_gpu_memory", 0, False, "hf_fp16"),
    ]
    print("| Scenario | HF Transformers FP16 | TinyServe | Speedup |")
    print("|---|---:|---:|---:|")
    for label, scen, metric, digits, higher_better, hf_sys in rows:
        hf, ts = get(hf_sys, scen, metric), get("tinyserve", scen, metric)
        if hf is None or ts is None:
            speed = "—"
        else:
            x = ts / hf if higher_better else hf / ts
            speed = f"**{x:.1f}×**" if x >= 1 else f"{x:.2f}× (HF better)"
        print(f"| {label} | {fmt(hf, digits)} | {fmt(ts, digits)} | {speed} |")
    print("| Decode tokens/s, batch 32 | — | — | not measured yet: batched decode is verified on Day 20 |")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "bench_v1.csv")
