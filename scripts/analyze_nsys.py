"""Summarize an Nsight Systems profile of build/generate_cli (plan §15.1).

Usage:
    nsys profile --trace=cuda,nvtx,cublas -o results/nsys_decode_b1 \\
        build/generate_cli --max-tokens 128 --no-eos --repeat 1
    nsys export --type sqlite -o results/nsys_decode_b1.sqlite results/nsys_decode_b1.nsys-rep
    python scripts/analyze_nsys.py results/nsys_decode_b1.sqlite --phase decode \\
        --timeline results/profile_decode_step.png

Works on the NVTX ranges that GPT2Model and generate_cli emit: "generate" (one timed run),
"prefill" / "decode" (one engine step), "attention" / "mlp" / "lm_head" / ... inside it.

For each step of the chosen phase it measures:
  - the step's wall time (decode: from one decode step to the next, i.e. one generated token);
  - GPU busy time: the union of kernel / memcpy / memset intervals in that window. The rest is
    the GPU sitting idle, waiting for the CPU (launch overhead, synchronization, host work);
  - kernels, copies and CUDA API calls per step;
  - time per model operation: every kernel is traced back to the CUDA call that launched it, and
    that call's innermost NVTX range ("attention", "mlp", "lm_head", ...). GEMMs are named by
    their order inside the range (attention: QKV then projection; mlp: fc then projection).
Prints markdown tables; optionally draws the median step as a timeline (needs matplotlib).
"""

import argparse
import bisect
import re
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict

GEMM_ORDER = {
    "attention": ["QKV GEMM", "attn proj GEMM"],
    "mlp": ["MLP fc GEMM", "MLP proj GEMM"],
    "lm_head": ["LM head GEMM"],
}
OWN_KERNELS = [  # (substring of the kernel name, operation label)
    ("residual_bias_layernorm", "residual + LayerNorm"),
    ("layernorm", "LayerNorm"),
    ("embedding_kernel", "embedding"),
    ("split_qkv_cache", "split_qkv_cache"),
    ("decode_attention", "decode_attention"),
    ("attn_scores", "naive attention"),
    ("attn_softmax", "naive attention"),
    ("attn_pv", "naive attention"),
    ("bias_gelu", "bias + GELU"),
    ("gather_rows", "gather last tokens"),
    ("argmax_kernel", "argmax"),
    ("f32_to_f16", "weight conversion"),
]
CONTAINERS = {"generate", "warmup", "prefill", "decode"}


def short_kernel(name: str) -> str:
    """A readable kernel name: drop template arguments and parameter lists."""
    name = re.sub(r"^void ", "", name).replace("<unnamed>::", "").replace("(anonymous namespace)::", "")
    name = name.split("(")[0]
    depth, out = 0, []
    for ch in name:  # remove <...> (nested)
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif depth == 0:
            out.append(ch)
    s = "".join(out)
    m = re.search(r"cutlass_80_\w*?gemm\w*", name)  # keep the cutlass tile configuration
    return f"{s}<{m.group(0)}>" if m and "cutlass" in s else s


def load(path: str):
    c = sqlite3.connect(path)
    tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}

    def rows(query: str, table: str) -> list:
        """nsys only creates a table if the profile has such events (e.g. no memsets)."""
        return list(c.execute(query)) if table in tables else []

    strings = dict(c.execute("SELECT id, value FROM StringIds"))
    nvtx = [
        (s, e, t if t is not None else strings.get(tid, "?"))
        for s, e, t, tid in c.execute(
            "SELECT start, end, text, textId FROM NVTX_EVENTS WHERE eventType = 59 AND end > start"
        )
    ]
    kernels = [
        (s, e, strings.get(n, "?"), corr)
        for s, e, n, corr in c.execute(
            "SELECT start, end, demangledName, correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL"
        )
    ]
    copies = rows(
        "SELECT start, end, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMCPY"
    )
    sets = rows("SELECT start, end, bytes FROM CUPTI_ACTIVITY_KIND_MEMSET", "CUPTI_ACTIVITY_KIND_MEMSET")
    api = {
        corr: (s, strings.get(n, "?"))
        for s, corr, n in c.execute("SELECT start, correlationId, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME")
    }
    api_starts = sorted(
        (s, strings.get(n, "?"))
        for s, n in c.execute("SELECT start, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME")
    )
    return nvtx, kernels, copies, sets, api, api_starts


def union_length(intervals):
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + (cur_e - cur_s if cur_e is not None else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sqlite")
    ap.add_argument("--phase", choices=["decode", "prefill"], default="decode")
    ap.add_argument("--timeline", help="write a PNG of the median step's timeline")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # "µ" on a Windows console
    nvtx, kernels, copies, sets, api, api_starts = load(args.sqlite)

    # Steps of the chosen phase inside the timed runs ("generate", not "warmup").
    runs = sorted((s, e) for s, e, t in nvtx if t == "generate")
    in_run = lambda t: any(s <= t < e for s, e in runs)
    steps = sorted((s, e) for s, e, t in nvtx if t == args.phase and in_run(s))
    phase_starts = sorted(s for s, e, t in nvtx if t in ("prefill", "decode") and in_run(s))
    run_ends = sorted(e for _, e in runs)
    windows = []  # (start, end): one step plus whatever runs until the next step begins
    for s, e in steps:
        i = bisect.bisect_right(phase_starts, s)
        nxt = phase_starts[i] if i < len(phase_starts) else None
        run_end = run_ends[bisect.bisect_left(run_ends, s)]
        windows.append((s, nxt if nxt is not None and nxt < run_end else run_end))
    if not windows:
        raise SystemExit(f"no '{args.phase}' steps inside a 'generate' range")

    # Innermost NVTX range of each CUDA call -> operation of each kernel.
    leaf_ranges = sorted((s, e, t) for s, e, t in nvtx if t not in CONTAINERS and not t.startswith("layer_"))
    leaf_starts = [r[0] for r in leaf_ranges]

    def leaf_at(t):
        i = bisect.bisect_right(leaf_starts, t) - 1
        while i >= 0:
            s, e, name = leaf_ranges[i]
            if s <= t < e:
                return (s, name)
            if e < t - 10_000_000:  # ranges are short; stop searching far back
                break
            i -= 1
        return (None, "(none)")

    gemm_seen = Counter()
    last_gemm_label = {}
    labelled = []  # (start, end, kernel short name, op)
    for s, e, name, corr in sorted(kernels):
        launch = api.get(corr, (s, "?"))[0]
        rng_start, rng = leaf_at(launch)
        op = next((label for key, label in OWN_KERNELS if key in name), None)
        if op is None:  # a cuBLAS kernel
            if "splitKreduce" in name:
                op = last_gemm_label.get(rng_start, "GEMM") + " (split-K reduce)"
            else:
                k = gemm_seen[rng_start]
                gemm_seen[rng_start] += 1
                order = GEMM_ORDER.get(rng, [])
                op = order[k] if k < len(order) else f"GEMM in {rng}"
                last_gemm_label[rng_start] = op
        labelled.append((s, e, short_kernel(name), op))
    copies.sort()
    sets.sort()
    starts = {id(x): [it[0] for it in x] for x in (labelled, copies, sets)}

    def in_window(items, w):
        """Items (sorted by start) that start inside window w."""
        lo = bisect.bisect_left(starts[id(items)], w[0])
        hi = bisect.bisect_left(starts[id(items)], w[1])
        return items[lo:hi]

    rows, per_op, per_kernel = [], defaultdict(float), defaultdict(lambda: [0.0, 0, set()])
    waits = sorted((s, e) for s, e, t in nvtx if t == "wait for GPU")
    wait_starts = [w[0] for w in waits]
    op_count = Counter()
    api_counter = Counter()
    for w in windows:
        ks = in_window(labelled, w)
        cs = in_window(copies, w)
        ms = in_window(sets, w)
        busy = union_length(
            [(k[0], k[1]) for k in ks] + [(c[0], c[1]) for c in cs] + [(m[0], m[1]) for m in ms]
        )
        lo = bisect.bisect_left(api_starts, (w[0], ""))
        n_api = 0
        for t, n in api_starts[lo:]:
            if t >= w[1]:
                break
            n_api += 1
            api_counter[n] += 1
        # CPU side: issuing the step's work (until "wait for GPU"), then waiting for the GPU.
        j = bisect.bisect_left(wait_starts, w[0])
        issue = wait = 0
        if j < len(waits) and waits[j][0] < w[1]:
            issue, wait = waits[j][0] - w[0], waits[j][1] - waits[j][0]
        rows.append(
            {
                "wall": w[1] - w[0],
                "busy": busy,
                "kernels": len(ks),
                "copies": len(cs),
                "memsets": len(ms),
                "api": n_api,
                "issue": issue,
                "wait": wait,
                "copy_time": sum(c[1] - c[0] for c in cs),
            }
        )
        for s, e, kname, op in ks:
            per_op[op] += e - s
            op_count[op] += 1
            pk = per_kernel[kname]
            pk[0] += e - s
            pk[1] += 1
            pk[2].add(op)

    n = len(rows)
    med = lambda key: statistics.median(r[key] for r in rows)
    wall, busy = med("wall"), med("busy")
    total_busy = sum(r["busy"] for r in rows)
    total_kernel = sum(per_op.values())
    print(f"## {args.phase}: {n} steps\n")
    print("| per step (median) | value |\n|---|---:|")
    print(f"| wall time | {wall / 1e3:.1f} µs ({1e9 / wall:.0f} steps/s) |")
    print(f"| GPU busy | {busy / 1e3:.1f} µs = **{100 * busy / wall:.0f}%** |")
    print(f"| GPU idle | {(wall - busy) / 1e3:.1f} µs = **{100 * (1 - busy / wall):.0f}%** |")
    print(f"| kernel launches | {med('kernels'):.0f} |")
    print(f"| memcpy / memset | {med('copies'):.0f} / {med('memsets'):.0f} |")
    print(f"| CUDA API calls | {med('api'):.0f} |")
    print(f"| time in memcpy | {med('copy_time') / 1e3:.1f} µs |")
    print(f"| CPU: issuing the step's work | {med('issue') / 1e3:.1f} µs |")
    print(f"| CPU: then waiting for the GPU | {med('wait') / 1e3:.1f} µs |\n")

    print("| operation | µs per step | % of GPU time | kernels per step |\n|---|---:|---:|---:|")
    for op, t in sorted(per_op.items(), key=lambda x: -x[1]):
        print(f"| {op} | {t / n / 1e3:.1f} | {100 * t / total_kernel:.1f}% | {op_count[op] / n:.0f} |")
    print(
        f"| **all kernels** | **{total_kernel / n / 1e3:.1f}** | 100% | "
        f"**{sum(op_count.values()) / n:.0f}** |\n"
    )

    print("Top 5 kernels:\n\n| # | kernel | operation | µs per step | % of GPU time | calls per step |")
    print("|---:|---|---|---:|---:|---:|")
    top = sorted(per_kernel.items(), key=lambda x: -x[1][0])[:5]
    for i, (kname, (t, cnt, ops)) in enumerate(top, 1):
        op = ", ".join(sorted(ops))
        print(
            f"| {i} | `{kname}` | {op} | {t / n / 1e3:.1f} | {100 * t / total_kernel:.1f}% | {cnt / n:.0f} |"
        )
    print(
        "\nCUDA API calls per step: "
        + ", ".join(f"{name} {cnt / n:.0f}" for name, cnt in api_counter.most_common(8))
    )
    print(f"\n(GPU busy over all steps: {100 * total_busy / sum(r['wall'] for r in rows):.0f}%)")

    if args.timeline:
        draw_timeline(args.timeline, windows, rows, nvtx, labelled, copies, args.phase)


def draw_timeline(path, windows, rows, nvtx, labelled, copies, phase):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    walls = [r["wall"] for r in rows]
    i = walls.index(sorted(walls)[len(walls) // 2])  # the median step
    w0, w1 = windows[i]
    us = lambda t: (t - w0) / 1e3
    colors = {
        "QKV GEMM": "#1f77b4",
        "attn proj GEMM": "#6baed6",
        "MLP fc GEMM": "#2ca02c",
        "MLP proj GEMM": "#98df8a",
        "LM head GEMM": "#d62728",
        "decode_attention": "#ff7f0e",
        "naive attention": "#ff7f0e",
        "argmax": "#9467bd",
    }
    fig, ax = plt.subplots(figsize=(16, 4.2))
    # CPU: NVTX ranges, one row per nesting level (parents first).
    ranges = sorted([(s, e, t) for s, e, t in nvtx if s < w1 and e > w0], key=lambda r: (r[0], -r[1]))
    levels = []  # end time of the open range at each level
    for s, e, t in ranges:
        lvl = next((j for j, end in enumerate(levels) if end <= s), None)
        if lvl is None:
            lvl = len(levels)
            levels.append(e)
        else:
            levels[lvl] = e
        y = 3.2 + 0.55 * lvl
        ax.barh(
            y,
            us(min(e, w1)) - us(max(s, w0)),
            left=us(max(s, w0)),
            height=0.45,
            color="#cccccc",
            edgecolor="#888888",
            linewidth=0.4,
        )
        if us(min(e, w1)) - us(max(s, w0)) > 0.025 * us(w1):  # label only wide-enough ranges
            ax.text(us(max(s, w0)) + 2, y, t, va="center", fontsize=6.5)
    # GPU: kernels and copies.
    for s, e, kname, op in labelled:
        if s < w1 and e > w0:
            ax.barh(
                1.5,
                max(us(e) - us(s), 0.3),
                left=us(s),
                height=0.8,
                color=colors.get(op, "#7f7f7f"),
                linewidth=0,
            )
    for s, e, b, kind in copies:
        if s < w1 and e > w0:
            ax.barh(0.5, max(us(e) - us(s), 0.3), left=us(s), height=0.6, color="black")
    ax.set_yticks([0.5, 1.5, 3.2])
    ax.set_yticklabels(["GPU copies", "GPU kernels", "CPU (NVTX)"])
    ax.set_xlim(0, us(w1))
    ax.set_xlabel("µs since the start of the step")
    shown = {op for s, e, _, op in labelled if op in colors and s < w1 and e > w0}
    names = [op for op in colors if op in shown] + ["other kernels"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors.get(op, "#7f7f7f")) for op in names]
    ax.legend(handles, names, loc="upper right", fontsize=7, ncol=4, framealpha=0.9)
    busy = rows[i]["busy"]
    ax.set_title(
        f"One {phase} step (median of {len(rows)}): {us(w1):.0f} µs wall, GPU busy "
        f"{100 * busy / (w1 - w0):.0f}% (white gaps = GPU idle)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
