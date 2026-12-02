"""Day 6: greedy generation vs Hugging Face (plan §14.3, criterion 4).

The first 32 greedy tokens must match HF FP32 on at least 9 of the 10 prompts. FP16 near-ties
can legitimately flip a token; when one does, we print the HF top-1/top-2 logit gap at that
step to show whether it was a near-tie (small gap) or a real bug (large gap).
"""

import pytest

pytestmark = pytest.mark.gpu

N_TOKENS = 32


def test_greedy_matches_hf(model, manifest32):
    matches = 0
    report = []
    for entry in manifest32["prompts"]:
        p, ids, hf = entry["index"], entry["ids"], entry["greedy"]
        ours = model.generate_greedy(ids, N_TOKENS)
        if ours == hf:
            matches += 1
            report.append(f"  p{p}: OK ({len(ours)} tokens)")
            continue
        step = next(
            (i for i, (a, b) in enumerate(zip(ours, hf, strict=False)) if a != b), min(len(ours), len(hf))
        )
        gap = entry["top2_gap"][step] if step < len(entry["top2_gap"]) else float("nan")
        report.append(
            f"  p{p}: DIFFERS at step {step}: ours {ours[step:step + 3]} vs HF {hf[step:step + 3]}"
            f" (HF top-2 logit gap there: {gap:.4f})"
        )
    print("\n" + "\n".join(report))
    print(f"  matched {matches}/10")
    assert matches >= 9, f"only {matches}/10 prompts match HF greedy output"


def test_greedy_is_deterministic(model, manifest32):
    ids = manifest32["prompts"][3]["ids"]
    assert model.generate_greedy(ids, 8) == model.generate_greedy(ids, 8)
