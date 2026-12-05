"""Shared settings and helpers for bench_e2e.py (TinyServe) and bench_hf_baseline.py (Hugging Face).

Both scripts must measure exactly the same scenarios (plan §16): same prompts, token counts,
warm-up and statistics. They live here so they cannot drift apart.
"""

import csv
import datetime
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights" / "gpt2"
CSV_PATH = ROOT / "results" / "bench_v1.csv"

WARMUP = 5  # discarded iterations (plan §16.1)
RUNS = 10  # measured iterations; report median and p90

# Batch-1 decode: "The quick brown fox jumps over the lazy dog" (tiktoken gpt2), then 128 new
# greedy tokens; the end-of-text token does not stop generation, so every run has 128 tokens.
DECODE_PROMPT = [464, 2068, 7586, 21831, 18045, 625, 262, 16931, 3290]
DECODE_NEW_TOKENS = 128
# Prefill: synthetic prompts of these lengths (speed does not depend on which tokens).
PREFILL_LENGTHS = [128, 512, 1024]

FIELDS = [
    "date",
    "commit",
    "system",
    "scenario",
    "metric",
    "unit",
    "median",
    "p90",
    "runs",
    "gpu",
    "driver",
    "cuda",
    "notes",
]


def pin_cpus(mask_hex: str | None) -> str:
    """Restrict this process (and threads it starts later) to the CPUs in a hex mask.

    Batch-1 decode is partly limited by how fast the CPU launches kernels, so the CPU core type
    matters: on the development laptop's hybrid i7-13650HX, Windows sometimes runs a background
    process on the slower E-cores, and decode then takes 4.2-4.3 ms/token instead of 2.4-2.5 ms
    (measured on Day 13). Pinning both systems to the same cores (there: P-cores = 0xFFF) makes
    runs comparable and repeatable. Returns a note for the CSV.
    """
    if not mask_hex:
        return "CPU affinity: not pinned"
    mask = int(mask_hex, 16)
    if os.name == "nt":
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), mask):
            raise OSError(f"SetProcessAffinityMask({mask:#x}) failed")
    else:
        os.sched_setaffinity(0, {i for i in range(mask.bit_length()) if mask >> i & 1})
    return f"CPU affinity {mask:#x}"


def add_cli_args(ap) -> None:
    ap.add_argument(
        "--cpu-affinity",
        metavar="HEXMASK",
        help="pin to these CPUs, e.g. FFF = CPUs 0-11 (the P-cores of an i7-13650HX)",
    )


def prefill_prompt(n: int) -> list[int]:
    """The same n pseudo-random token ids for every system."""
    return np.random.default_rng(1234).integers(0, 50000, size=n).tolist()


def summarize(samples: list[float]) -> tuple[float, float]:
    """Median and 90th percentile."""
    return float(np.median(samples)), float(np.percentile(samples, 90))


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(
            cmd, check=False, capture_output=True, text=True, cwd=ROOT, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def environment(cuda: str) -> dict:
    """GPU, driver, CUDA version, commit and date for every CSV row (plan §16.1)."""
    smi = _run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    gpu, _, driver = smi.splitlines()[0].partition(", ") if smi else ("?", "", "?")
    return {
        "date": datetime.date.today().isoformat(),
        "commit": _run(["git", "describe", "--always", "--dirty", "--exclude", "*"]) or "?",
        "gpu": gpu,
        "driver": driver,
        "cuda": cuda,
    }


def write_rows(system: str, rows: list[dict], env: dict, path: Path = CSV_PATH) -> None:
    """Replace this system's rows in the shared results CSV, keeping the other systems' rows."""
    kept = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            kept = [r for r in csv.DictReader(f) if r["system"] != system]
    new = [{**env, "system": system, **r} for r in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in kept + new:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"wrote {len(new)} rows for '{system}' to {os.path.relpath(path, ROOT)}")


def row(scenario: str, metric: str, unit: str, samples: list[float], notes: str = "") -> dict:
    """A time metric: median and p90 (the slow tail) of the samples."""
    med, p90 = summarize(samples)
    return {
        "scenario": scenario,
        "metric": metric,
        "unit": unit,
        "median": f"{med:.4g}",
        "p90": f"{p90:.4g}",
        "runs": len(samples),
        "notes": notes,
    }


def rate_row(scenario: str, metric: str, count: float, ms_samples: list[float], notes: str = "") -> dict:
    """A throughput (count per second) derived from time samples in ms. The "p90" column is the
    rate at the p90 time, i.e. the slow tail, so that p90 means "worse" for every metric."""
    med, p90 = summarize(ms_samples)
    return {
        "scenario": scenario,
        "metric": metric,
        "unit": "tokens/s",
        "median": f"{1000 * count / med:.4g}",
        "p90": f"{1000 * count / p90:.4g}",
        "runs": len(ms_samples),
        "notes": notes,
    }
