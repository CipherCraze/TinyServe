"""Print every tensor in a .safetensors file and check GPT-2's parameter count.

An independent (Python/NumPy) cross-check of the C++ loader: both must report
124,439,808 parameters, and the sample values printed here must match the ones
printed by the C++ test `Weights.LoadsGPT2AndMatchesFile`.

Usage:
    python scripts/inspect_weights.py [path/to/model.safetensors]
"""

import sys
from pathlib import Path

from safetensors.numpy import load_file

EXPECTED_PARAMS = 124_439_808
C = 768


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "weights" / "gpt2" / "model.safetensors"
    tensors = load_file(str(path))

    total = 0
    for name in sorted(tensors):
        t = tensors[name]
        key = name.removeprefix("transformer.")
        skipped = key.endswith((".attn.bias", ".attn.masked_bias"))
        if not skipped:
            total += t.size
        tag = "  (mask buffer, skipped)" if skipped else ""
        print(f"{name:40s} {list(t.shape)!s:16s} {t.dtype}{tag}")

    def get(name: str):
        return tensors.get(name, tensors.get("transformer." + name))

    print("\nSample values (compare with the C++ test output):")
    samples = [
        ("wte.weight", 0),
        ("wte.weight", 50256 * C + 767),
        ("wpe.weight", 1023 * C + 5),
        ("h.5.attn.c_attn.weight", 100 * 3 * C + 2000),
        ("h.11.mlp.c_proj.bias", 767),
    ]
    for name, idx in samples:
        print(f"  {name:24s} [{idx:8d}]  {get(name).reshape(-1)[idx]: .6f}")

    ok = total == EXPECTED_PARAMS
    print(f"\nParameters: {total:,} (expected {EXPECTED_PARAMS:,}) -> {'OK' if ok else 'MISMATCH'}")
    print(f"FP16 size on GPU: {total * 2 / 1e6:.1f} MB")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
