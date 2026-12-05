"""Write real GPT-2 next-token logits for benchmarking CPU sampling.

Usage:
    python scripts/dump_logits.py build/real_logits.bin
    build/bench_kernels --logits build/real_logits.bin

Takes the 10 reference prompts, continues each with 24 sampled tokens, and saves the logits at
three positions per sequence: a raw float32 array of shape [30, 50257] (6 MB, so it goes in
the git-ignored build/ folder).
Real logits matter for sampling speed: they are far more peaked than random ones, so top-p
keeps ~80 tokens (median) instead of tens of thousands.

Needs the built _tinyserve module, the weights and ref/fp32/manifest.json (run with .venv-ref).
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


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


def main(out: str) -> None:
    engine = import_engine()
    model = engine.GPT2Model(str(ROOT / "weights" / "gpt2" / "model.safetensors"))
    manifest = json.loads((ROOT / "ref" / "fp32" / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for entry in manifest["prompts"]:
        ids = entry["ids"] + model.generate(
            entry["ids"], 24, temperature=1.0, seed=entry["index"], stop_at_eos=False
        )
        full = model.forward_logits(ids, all_positions=True)
        rows += [full[len(ids) // 3], full[len(ids) // 2], full[len(ids) - 1]]
    logits = np.stack(rows).astype(np.float32)
    logits.tofile(out)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    nucleus = (np.cumsum(-np.sort(-p, axis=1), axis=1) < 0.9).sum(1) + 1
    print(
        f"wrote {out}: {logits.shape}; top-p 0.9 nucleus size median {int(np.median(nucleus))}, "
        f"max {nucleus.max()}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
