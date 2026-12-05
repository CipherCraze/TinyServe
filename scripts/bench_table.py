"""Merge bench_kernels CSVs into one markdown before/after table.

Usage:
    python scripts/bench_table.py results/bench_kernels_before.csv results/bench_kernels_after.csv

Prints one row per (kernel, shape) with the time and achieved GB/s of each CSV (in the order
given) and the speedup of the last one over the first. Only the standard library is used.
"""

import csv
import sys


def load(path: str) -> tuple[str, dict[tuple[str, str], dict[str, str]]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[0]["label"], {(r["kernel"], r["shape"]): r for r in rows}


def main(paths: list[str]) -> None:
    runs = [load(p) for p in paths]
    labels = [label for label, _ in runs]
    first = runs[0][1]
    head = ["kernel", "shape"]
    for label in labels:
        head += [f"{label} (µs)", f"{label} GB/s"]
    head += ["speedup"]
    print("| " + " | ".join(head) + " |")
    print("|" + "|".join(["---"] * 2 + ["---:"] * (len(head) - 2)) + "|")
    for key in first:  # keep the benchmark's own order
        cells = [key[0], key[1]]
        for _, data in runs:
            r = data.get(key)
            if r is None:
                cells += ["-", "-"]
                continue
            # GB/s means nothing for a single token (pure launch latency) or CPU work (bytes 0).
            no_gbs = key[1] == "N=1" or float(r["bytes"]) == 0
            gbs = "-" if no_gbs else f"{float(r['gbs']):.0f}"
            cells += [f"{float(r['time_us']):.1f}", gbs]
        last = runs[-1][1].get(key)
        speedup = float(first[key]["time_us"]) / float(last["time_us"]) if last else float("nan")
        cells.append(f"{speedup:.2f}×")
        print("| " + " | ".join(cells) + " |")
    r0 = next(iter(first.values()))
    print(
        f"\nGPU: {r0['gpu']}. Theoretical peak {float(r0['peak_gbs']):.0f} GB/s; "
        f"measured device-to-device copy {float(r0['copy_gbs']):.0f} GB/s."
    )


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1:])
