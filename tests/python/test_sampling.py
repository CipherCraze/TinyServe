"""Day 11: sampling and GPU argmax at the model level (plan §11).

generate(ids, n, temperature, top_k, top_p, seed): temperature 0 is greedy with the GPU argmax;
otherwise the next token is drawn on the CPU from the logits, reproducibly for a given seed.
(test_decode.py checks that GPU-argmax greedy equals the CPU-argmax recompute reference.)
"""

import pytest

pytestmark = pytest.mark.gpu

N = 32


@pytest.mark.parametrize(
    "temperature,top_k,top_p",
    [(1.0, 0, 1.0), (0.8, 50, 1.0), (1.0, 0, 0.9), (0.7, 40, 0.95)],
)
def test_seeded_sampling_is_reproducible(model, manifest32, temperature, top_k, top_p):
    ids = manifest32["prompts"][0]["ids"]
    kw = {"temperature": temperature, "top_k": top_k, "top_p": top_p, "stop_at_eos": False}
    a = model.generate(ids, N, seed=123, **kw)
    b = model.generate(ids, N, seed=123, **kw)
    assert a == b
    assert len(a) == N
    assert model.generate(ids, N, seed=124, **kw) != a  # another seed, another text


def test_reproducible_after_other_work(model, manifest32):
    """The seed alone decides the output: generating something else in between changes nothing."""
    ids = manifest32["prompts"][4]["ids"]
    a = model.generate(ids, N, temperature=1.0, seed=7, stop_at_eos=False)
    model.generate(manifest32["prompts"][8]["ids"], 10, temperature=1.0, seed=99)
    model.generate_greedy(manifest32["prompts"][2]["ids"], 5)
    assert model.generate(ids, N, temperature=1.0, seed=7, stop_at_eos=False) == a


def test_greedy_settings_equal_argmax(model, manifest32):
    """temperature 0, or top_k 1 at any temperature, must give exactly the greedy tokens."""
    for p in (0, 6, 9):
        ids = manifest32["prompts"][p]["ids"]
        greedy = model.generate_greedy(ids, N)
        assert model.generate(ids, N, temperature=0.0, seed=5) == greedy
        assert model.generate(ids, N, temperature=1.3, top_k=1, seed=5) == greedy
        assert model.generate(ids, N, temperature=0.9, top_p=1e-6, seed=6) == greedy


def test_bad_sampling_params_raise(model):
    for kw in ({"temperature": -1.0}, {"top_k": -1}, {"top_p": 0.0}, {"top_p": 1.5}):
        with pytest.raises(ValueError):
            model.generate([464], 4, **kw)
