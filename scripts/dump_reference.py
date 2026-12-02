"""Dump Hugging Face GPT-2 activations as ground truth for the C++ engine (plan §14.2, Day 3).

For each of 10 fixed prompts, in FP32 and in FP16, saves:
  embed      output of wte + wpe (the `drop` module; dropout is off in eval mode)   [T, 768]
  ln1_0      output of layer 0's first LayerNorm                                    [T, 768]
  block_{l}  residual stream after block l (l = 0..11)                              [T, 768]
  ln_f       output of the final LayerNorm                                          [T, 768]
  logits                                                                            [T, 50257]

Each tensor is written as ref/<precision>/p<i>_<name>.bin (raw little-endian float32, even for
the FP16 run) plus a .json with shape, prompt and token ids. ref/<precision>/manifest.json also
holds the first 32 greedy tokens per prompt and the top-1/top-2 logit gap at each step, used on
Day 6 to tell real bugs from FP16 near-ties (plan §14.3).

Every tensor is checked for NaN/inf, and each prompt is run twice and must give bit-identical
logits; otherwise the script stops (a bad answer key would make every engine test meaningless).

Usage:
    .venv-ref\\Scripts\\python scripts/dump_reference.py [--weights weights/gpt2] [--out ref]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tiktoken
import torch
from transformers import GPT2LMHeadModel

PROMPTS = [
    "The quick brown fox jumps over the lazy dog because",  # p0: the plan's Day 3 checkpoint
    "Hello",  # single token: T = 1 edge case
    "In a distant galaxy,",
    "The GPU is",
    "Café naïve résumé — 東京 🚀 multi-byte characters and accents.",  # Unicode
    "one two three one two three one two three one two three one two three",  # repeated pattern
    "def fibonacci(n):\n    if n < 2:\n        return n\n",  # code + whitespace tokens
    "1, 1, 2, 3, 5, 8, 13, 21,",
    (  # long prompt (~180 tokens)
        "Large language models generate text one token at a time. During the prefill phase the "
        "whole prompt is processed in parallel, which keeps the GPU's arithmetic units busy. During "
        "the decode phase only a single new token is processed per step, so the GPU spends most of "
        "its time reading weights and cached keys and values from memory rather than computing. "
        "This is why decoding is said to be memory-bandwidth bound, and why serving systems batch "
        "many requests together: the weights are read once per step and shared by every sequence "
        "in the batch. A key-value cache stores the attention keys and values of earlier tokens so "
        "they never have to be recomputed, trading memory capacity for speed. Continuous batching "
        "goes one step further by letting requests join and leave the batch between steps."
    ),
    "Q: What is the capital of France?\nA:",
]
GREEDY_TOKENS = 32


def load_model(weights: Path, dtype: torch.dtype) -> GPT2LMHeadModel:
    kwargs = {"attn_implementation": "eager"}
    try:
        model = GPT2LMHeadModel.from_pretrained(weights, dtype=dtype, **kwargs)
    except TypeError:  # older transformers versions call it torch_dtype
        model = GPT2LMHeadModel.from_pretrained(weights, torch_dtype=dtype, **kwargs)
    return model.cuda().eval()


def save(out_dir: Path, stem: str, arr: np.ndarray, meta: dict) -> None:
    arr = np.ascontiguousarray(arr, dtype="<f4")
    arr.tofile(out_dir / f"{stem}.bin")
    (out_dir / f"{stem}.json").write_text(json.dumps({"shape": list(arr.shape), **meta}), encoding="utf-8")


@torch.no_grad()
def dump(model: GPT2LMHeadModel, enc, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    acts: dict[str, torch.Tensor] = {}

    def hook(name):
        def fn(_module, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            acts[name] = t.detach()

        return fn

    tr = model.transformer
    handles = [tr.drop.register_forward_hook(hook("embed"))]
    handles.append(tr.h[0].ln_1.register_forward_hook(hook("ln1_0")))
    for i, blk in enumerate(tr.h):
        handles.append(blk.register_forward_hook(hook(f"block_{i}")))
    handles.append(tr.ln_f.register_forward_hook(hook("ln_f")))

    manifest = {"prompts": []}
    for p, prompt in enumerate(PROMPTS):
        ids = enc.encode(prompt)
        acts.clear()
        logits = model(torch.tensor([ids], device="cuda")).logits
        acts["logits"] = logits
        # Self-checks: this file is the answer key for every engine test, so a corrupted dump
        # (e.g. from an unstable GPU) must fail loudly instead of silently breaking tests.
        snapshot = {name: t[0].float().cpu().numpy() for name, t in acts.items()}
        for name, arr in snapshot.items():
            if not np.isfinite(arr).all():
                raise RuntimeError(f"p{p}_{name}: contains NaN/inf")
        again = model(torch.tensor([ids], device="cuda")).logits[0].float().cpu().numpy()
        if not np.array_equal(again, snapshot["logits"]):
            diff = float(np.abs(again - snapshot["logits"]).max())
            raise RuntimeError(f"p{p}: two identical runs gave different logits (max diff {diff})")
        meta = {"prompt": prompt, "ids": ids}
        for name, arr in snapshot.items():
            save(out_dir, f"p{p}_{name}", arr, meta)

        # Greedy continuation with HF's own KV cache, recording how close each choice was.
        gen = model.generate(
            torch.tensor([ids], device="cuda"),
            max_new_tokens=GREEDY_TOKENS,
            do_sample=False,
            pad_token_id=50256,
            output_scores=True,
            return_dict_in_generate=True,
        )
        new_tokens = gen.sequences[0, len(ids) :].tolist()
        gaps = []
        for scores in gen.scores:
            top2 = torch.topk(scores[0].float(), 2).values
            gaps.append(round(float(top2[0] - top2[1]), 5))
        manifest["prompts"].append(
            {"index": p, "prompt": prompt, "ids": ids, "greedy": new_tokens, "top2_gap": gaps}
        )
        print(f"  p{p}: {len(ids):3d} tokens -> {enc.decode(new_tokens)[:60]!r}")

    for h in handles:
        h.remove()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=root / "weights" / "gpt2")
    ap.add_argument("--out", type=Path, default=root / "ref")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    enc = tiktoken.get_encoding("gpt2")
    for name, dtype in [("fp32", torch.float32), ("fp16", torch.float16)]:
        print(f"[{name}] loading {args.weights}")
        model = load_model(args.weights, dtype)
        dump(model, enc, args.out / name)
        del model
        torch.cuda.empty_cache()
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()
