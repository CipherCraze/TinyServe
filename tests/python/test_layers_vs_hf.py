"""Day 6: every layer of our FP16 engine vs Hugging Face FP32 (plan §14.3).

For each of the 10 reference prompts and every recorded activation (embed, ln1_0, block_0..11,
ln_f, logits) we check:
  1. cosine similarity >= 0.999 (logits >= 0.9995)
  2. relative max error  max|ours - ref| / max|ref| <= 1e-2, OR
  3. within 2x of PyTorch's own FP16 error vs FP32 (the plan's "most defensible" criterion).

Why 2 OR 3: GPT-2's residual stream has a few huge outlier dimensions, so in the last block and
the logits even PyTorch FP16 exceeds 1e-2. Being as accurate as PyTorch FP16 is the real goal.
"""

import numpy as np
import pytest
from conftest import load_ref

pytestmark = pytest.mark.gpu

NAMES = ["embed", "ln1_0"] + [f"block_{i}" for i in range(12)] + ["ln_f", "logits"]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def rel_max(a: np.ndarray, ref: np.ndarray) -> float:
    return float(np.abs(a - ref).max() / np.abs(ref).max())


def test_shapes(model, manifest32):
    ids = manifest32["prompts"][0]["ids"]
    acts = model.forward_debug(ids)
    assert set(acts) == set(NAMES)
    for name in NAMES:
        cols = 50257 if name == "logits" else 768
        assert acts[name].shape == (len(ids), cols), name


def test_forward_logits_matches_debug(model, manifest32):
    """The fast path (LM head on the last position only) gives the same last row."""
    ids = manifest32["prompts"][0]["ids"]
    last = model.forward_logits(ids)
    full = model.forward_logits(ids, all_positions=True)
    assert last.shape == (50257,) and full.shape == (len(ids), 50257)
    np.testing.assert_allclose(last, full[-1], rtol=0, atol=1e-3)


@pytest.mark.parametrize("p", range(10))
def test_layers_match_hf(model, manifest32, p):
    ids = manifest32["prompts"][p]["ids"]
    acts = model.forward_debug(ids)
    print(f"\nprompt {p} (T={len(ids)})")
    print(f"  {'layer':8s} {'cosine':>10s} {'rel_max':>9s} {'HF-fp16':>9s} {'ratio':>6s}")
    failures = []
    for name in NAMES:
        ref = load_ref("fp32", p, name)
        ref16 = load_ref("fp16", p, name)
        ours = acts[name]
        c, r, r16 = cosine(ours, ref), rel_max(ours, ref), rel_max(ref16, ref)
        print(f"  {name:8s} {c:10.7f} {r:9.2e} {r16:9.2e} {r / r16:6.2f}")
        min_cos = 0.9995 if name == "logits" else 0.999
        if c < min_cos:
            failures.append(f"{name}: cosine {c:.6f} < {min_cos}")
        if r > 1e-2 and r > 2 * r16:
            failures.append(f"{name}: rel_max {r:.2e} > 1e-2 and > 2x HF-fp16 ({r16:.2e})")
    assert not failures, "; ".join(failures)
