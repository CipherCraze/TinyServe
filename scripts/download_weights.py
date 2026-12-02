"""Download GPT-2 small (124M) weights from Hugging Face (plan Day 2).

Usage:
    python scripts/download_weights.py [--out weights/gpt2]

Saves model.safetensors (~548 MB, FP32) plus config.json into the output folder.
"""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "openai-community/gpt2"
FILES = ["model.safetensors", "config.json"]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=root / "weights" / "gpt2")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for name in FILES:
        target = args.out / name
        if target.exists():
            print(f"[skip] {target} already exists")
            continue
        print(f"[download] {REPO_ID}/{name}")
        cached = hf_hub_download(repo_id=REPO_ID, filename=name)
        shutil.copyfile(cached, target)
        print(f"[ok] {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
