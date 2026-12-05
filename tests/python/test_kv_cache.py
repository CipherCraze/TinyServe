"""Day 8: the KV cache at the model level (plan §10).

forward_logits() now writes every layer's keys/values into a cache slot and attention reads
them back from there. forward_cached(slot, start_pos, ids) continues a sequence from what an
earlier call left in the slot. If the cache works, feeding a prompt in pieces must give the same
logits as feeding it in one go. (The per-layer comparison with Hugging Face in
test_layers_vs_hf.py also runs through the cache now.)
"""

import itertools

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

V = 50257


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def assert_logits_close(a: np.ndarray, b: np.ndarray, what: str) -> None:
    # Not bit-identical: chunks change the GEMM shapes, cuBLAS then picks other algorithms and
    # FP16 rounds differently. Measured on Day 8: max |diff| 0.03-0.45, the same size as
    # PyTorch's own FP16-vs-FP32 logit error (0.13-0.44). A real cache bug (wrong slot or
    # position) changes logits by many units. (Top tokens can flip at FP16 near-ties, e.g.
    # prompt 8, so they aren't compared.)
    diff = float(np.abs(a - b).max())
    assert diff < 0.6, f"{what}: max |diff| = {diff:.4f}"
    assert cosine(a, b) > 0.99999, f"{what}: cosine = {cosine(a, b):.7f}"


def test_cache_info(model):
    assert model.num_slots == 8
    # 36 KB per token: 2 (k, v) x 12 layers x 768 x 2 bytes.
    assert model.kv_cache_bytes == 2 * 12 * 768 * 2 * model.max_tokens * model.num_slots


@pytest.mark.parametrize("p", [0, 4, 6, 8, 9])
def test_chunked_prefill_matches_one_pass(model, manifest32, p):
    ids = manifest32["prompts"][p]["ids"]
    full = model.forward_logits(ids, all_positions=True)
    # Three uneven chunks, then one token at a time for the last two (what decode will do).
    cuts = [0, len(ids) // 3, len(ids) // 3 + 5, len(ids) - 2, len(ids) - 1, len(ids)]
    slot = 3
    for a, b in itertools.pairwise(cuts):
        if a == b:
            continue
        part = model.forward_cached(slot, a, ids[a:b], all_positions=True)
        assert part.shape == (b - a, V)
        assert_logits_close(part, full[a:b], f"prompt {p}, positions {a}..{b - 1}")


def test_slots_do_not_interfere(model, manifest32):
    ids_a = manifest32["prompts"][4]["ids"]  # 23 tokens
    ids_b = manifest32["prompts"][2]["ids"]
    want_a = model.forward_logits(ids_a)
    h = len(ids_a) // 2
    model.forward_cached(5, 0, ids_a[:h])
    # Another sequence uses other slots in between, including slot 0 (forward_logits' scratch).
    model.forward_cached(6, 0, ids_b)
    model.forward_logits(ids_b)
    got_a = model.forward_cached(5, h, ids_a[h:])
    assert_logits_close(got_a, want_a, "slot 5 after other slots were used")


def test_bad_arguments_raise(model):
    with pytest.raises(ValueError):
        model.forward_cached(model.num_slots, 0, [1, 2, 3])  # no such slot
    with pytest.raises(ValueError):
        model.forward_cached(-1, 0, [1])
    with pytest.raises(ValueError):
        model.forward_cached(0, model.max_tokens - 1, [1, 2])  # runs past the end of the slot
    with pytest.raises(ValueError):
        model.forward_cached(0, 0, [])
