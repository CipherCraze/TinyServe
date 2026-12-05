"""Day 8: the KV cache at the model level (plan §10).

forward_logits() now writes every layer's keys/values into a cache slot and attention reads
them back from there. forward_cached(slot, start_pos, ids) continues a sequence from what an
earlier call left in the slot. If the cache works, feeding a prompt in pieces must give the same
logits as feeding it in one go. (The per-layer comparison with Hugging Face in
test_layers_vs_hf.py also runs through the cache now.)
"""

import itertools

import pytest
from conftest import assert_logits_close_to_hf

pytestmark = pytest.mark.gpu

V = 50257


def test_cache_info(model):
    assert model.num_slots == 8
    # 36 KB per token: 2 (k, v) x 12 layers x 768 x 2 bytes.
    assert model.kv_cache_bytes == 2 * 12 * 768 * 2 * model.max_tokens * model.num_slots


@pytest.mark.parametrize("p", [0, 4, 6, 8, 9])
def test_chunked_prefill_matches_one_pass(model, manifest32, p):
    # Not bit-identical to one pass: chunks change the GEMM shapes, so cuBLAS picks other
    # algorithms and FP16 rounds differently. Each chunk must be as accurate as a full pass.
    ids = manifest32["prompts"][p]["ids"]
    # Three uneven chunks, then one token at a time for the last two (what decode will do).
    cuts = [0, len(ids) // 3, len(ids) // 3 + 5, len(ids) - 2, len(ids) - 1, len(ids)]
    slot = 3
    for a, b in itertools.pairwise(cuts):
        if a == b:
            continue
        part = model.forward_cached(slot, a, ids[a:b], all_positions=True)
        assert part.shape == (b - a, V)
        assert_logits_close_to_hf(part, p, slice(a, b), f"prompt {p}, positions {a}..{b - 1}")


def test_slots_do_not_interfere(model, manifest32):
    ids_a = manifest32["prompts"][4]["ids"]  # 23 tokens
    ids_b = manifest32["prompts"][2]["ids"]
    h = len(ids_a) // 2
    model.forward_cached(5, 0, ids_a[:h])
    # Another sequence uses other slots in between, including slot 0 (forward_logits' scratch).
    model.forward_cached(6, 0, ids_b)
    model.forward_logits(ids_b)
    got_a = model.forward_cached(5, h, ids_a[h:])  # logits of the last position
    n = len(ids_a)
    assert_logits_close_to_hf(got_a[None], 4, slice(n - 1, n), "slot 5 after other slots were used")


def test_bad_arguments_raise(model):
    with pytest.raises(ValueError):
        model.forward_cached(model.num_slots, 0, [1, 2, 3])  # no such slot
    with pytest.raises(ValueError):
        model.forward_cached(-1, 0, [1])
    with pytest.raises(ValueError):
        model.forward_cached(0, model.max_tokens - 1, [1, 2])  # runs past the end of the slot
    with pytest.raises(ValueError):
        model.forward_cached(0, 0, [])


def test_all_positions_logits_buffer_is_allocated_on_first_use(engine_module, manifest32):
    """Day 14: the [max_tokens, V] FP32 logits buffer is only needed by debug/test calls, so the
    model allocates it on the first such call (once), not at startup."""
    from conftest import WEIGHTS

    small = engine_module.GPT2Model(str(WEIGHTS), max_tokens=256, num_slots=1)
    expected_mib = 256 * 50257 * 4 / 2**20  # 49 MiB
    ids = manifest32["prompts"][0]["ids"]
    small.forward_logits(ids)  # normal path: no big buffer
    free0 = engine_module.gpu_memory_info()[0]
    small.forward_logits(ids, all_positions=True)
    free1 = engine_module.gpu_memory_info()[0]
    small.forward_logits(ids, all_positions=True)
    free2 = engine_module.gpu_memory_info()[0]
    used_mib, again_mib = (free0 - free1) / 2**20, (free1 - free2) / 2**20
    assert expected_mib - 4 <= used_mib <= expected_mib + 8, used_mib
    assert abs(again_mib) < 4, again_mib  # reused, not allocated again
