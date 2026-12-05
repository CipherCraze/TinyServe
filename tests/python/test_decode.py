"""Day 9: the decode path (plan §9.7, §21 Day 9).

generate_greedy now runs the prompt once (prefill) and then ONE token per step (decode), reading
everything earlier from the KV cache. generate_greedy_recompute is the Day 6 version that re-runs
the whole sequence for every token. Both must produce exactly the same tokens.
"""

import pytest
from conftest import assert_logits_close_to_hf

pytestmark = pytest.mark.gpu

N_TOKENS = 32


def test_kv_cached_greedy_matches_recompute(model, manifest32):
    """The Day 9 checkpoint: identical greedy tokens on all 10 prompts."""
    for entry in manifest32["prompts"]:
        p, ids = entry["index"], entry["ids"]
        cached = model.generate_greedy(ids, N_TOKENS)
        recompute = model.generate_greedy_recompute(ids, N_TOKENS)
        assert cached == recompute, f"prompt {p}: cached {cached} vs recompute {recompute}"


@pytest.mark.parametrize("p", [0, 6, 8])
def test_decode_steps_are_accurate(model, manifest32, p):
    """Prefill all but the last few tokens, then feed the rest one decode step at a time: each
    step's logits must be as accurate (vs HF FP32) as a full forward pass is."""
    ids = manifest32["prompts"][p]["ids"]
    k = max(1, len(ids) - 6)
    slot = 4
    model.forward_cached(slot, 0, ids[:k])
    for pos in range(k, len(ids)):
        logits = model.decode([slot], [pos], [ids[pos]])
        assert logits.shape == (1, 50257)
        assert_logits_close_to_hf(logits, p, slice(pos, pos + 1), f"prompt {p}, position {pos}")


def test_generation_stops_at_max_tokens(engine_module, manifest32):
    """With max_tokens = 12 a sequence can never be longer than 12 tokens, cached or not."""
    from conftest import WEIGHTS

    small = engine_module.GPT2Model(str(WEIGHTS), max_tokens=12, num_slots=1)
    ids = manifest32["prompts"][0]["ids"]  # 10 tokens
    cached = small.generate_greedy(ids, 50, stop_at_eos=False)
    assert len(ids) + len(cached) == 12
    assert cached == small.generate_greedy_recompute(ids, 50, stop_at_eos=False)


def test_decode_rejects_bad_steps(model):
    model.forward_cached(1, 0, [464, 3290])
    with pytest.raises(ValueError):
        model.decode([1, 1], [2, 3], [5, 6])  # same slot twice in one step
    with pytest.raises(ValueError):
        model.decode([1], [model.max_tokens], [5])  # past the end of the slot
    with pytest.raises(ValueError):
        model.decode([1], [2], [50257])  # no such token
    with pytest.raises(ValueError):
        model.decode([1, 2], [2], [5])  # list lengths differ


def test_step_bindings_match_generate(model, manifest32):
    """prefill_greedy / decode_greedy (used by scripts/bench_e2e.py) give generate_greedy's tokens."""
    for p in (0, 8):
        ids = manifest32["prompts"][p]["ids"]
        want = model.generate_greedy(ids, 16, stop_at_eos=False)
        got = [model.prefill_greedy(2, ids)]
        for i in range(15):
            got.append(model.decode_greedy([2], [len(ids) + i], [got[-1]])[0])
        assert got == want, f"prompt {p}"
    with pytest.raises(ValueError):
        model.decode_greedy([2, 3], [1], [5])


def test_gpu_memory_and_device_info(engine_module):
    free, total = engine_module.gpu_memory_info()
    assert 0 < free <= total
    info = engine_module.device_info()
    assert info["sm"] >= 75 and info["name"]
