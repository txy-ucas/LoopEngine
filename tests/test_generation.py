from pathlib import Path

import mlx.core as mx
import pytest

from loopengine import Engine, GenerateConfig
from loopengine.halt import gate_should_exit

TINY = Path(__file__).resolve().parents[1] / "models" / "tiny-loop"


@pytest.fixture
def engine():
    return Engine.from_dir(TINY)


@pytest.mark.parametrize(
    "options", [{}, {"speculate": True}, {"speculate": True, "device_spec": True}]
)
def test_zero_and_one_token_budgets(engine, options):
    prompt = "a repeated prompt"
    empty = engine.generate(
        prompt, GenerateConfig(max_tokens=0, reuse_prefix=True, **options)
    )
    assert empty.token_ids == [] and empty.text == ""
    assert empty.generated_tokens == empty.mean_loops == empty.decode_s == 0
    one = engine.generate(
        prompt, GenerateConfig(max_tokens=1, reuse_prefix=True, **options)
    )
    assert one.reused_tokens == len(prompt) - 1
    assert one.generated_tokens == len(one.token_ids) == 1
    assert one.mean_loops == 4
    assert one.decode_tok_s >= 0


@pytest.mark.parametrize(
    "options", [{}, {"speculate": True}, {"speculate": True, "device_spec": True}]
)
def test_first_token_eos_does_not_count_lookahead(engine, options):
    prompt = "first"
    first = engine.generate(prompt, GenerateConfig(max_tokens=1))
    engine.tokenizer.eos_id = first.token_ids[0]
    early = engine.generate(prompt, GenerateConfig(max_tokens=8, **options))
    assert early.token_ids == first.token_ids
    assert early.mean_loops == first.mean_loops
    assert early.cache_bytes == first.cache_bytes


def test_chunked_prefill_only_projects_last_position(engine, monkeypatch):
    prompt = "Loop transformers"
    full = engine.generate(prompt, GenerateConfig(max_tokens=1))
    head = engine.model.lm_head
    calls = []

    def recording_head(hidden):
        calls.append(hidden.shape[1])
        return head(hidden)

    monkeypatch.setattr(engine.model, "lm_head", recording_head)
    chunked = engine.generate(prompt, GenerateConfig(max_tokens=1, prefill_chunk=3))
    assert calls == [1]
    assert chunked.token_ids == full.token_ids
    assert chunked.mean_loops == full.mean_loops == 4


def test_gate_accumulates_only_observed_exit_mass(engine):
    half = mx.zeros((1, 1, 1))
    assert not gate_should_exit([half], 0.75)
    assert gate_should_exit([half, half], 0.75)
    assert not gate_should_exit([half] * 4, 1.0)
    # The built-in model uses zero gate logits, so cumulative probabilities
    # after the first three loops are 0.5, 0.75, 0.875.
    for threshold, depth in [(0.5, 1), (0.75, 2), (0.85, 3), (1.0, 4)]:
        cfg = GenerateConfig(max_tokens=3, halt="gate", halt_threshold=threshold)
        result = engine.generate("gate", cfg)
        assert result.mean_loops == depth
        assert result.halt_count == (3 if depth < 4 else 0)


@pytest.mark.parametrize("policy", ["full", "kv_int8", "decode_last", "ring"])
def test_fixed_exit_commits_current_token(engine, policy):
    model = engine.model
    cache = model.make_cache(6, policy, 4, 2)
    model.forward(mx.array([[1, 2]]), cache, 4, halt="fixed", halt_threshold=2)
    cache.begin_decode()
    _, stats = model.forward(mx.array([[3]]), cache, 4, halt="fixed", halt_threshold=2)
    assert stats.halted and stats.loops_ran == 2
    assert cache.offset == 3
    for plane in range(cache.n_planes):
        k, v = cache._read(plane, 3, 2)
        assert mx.any(k != 0).item() and mx.any(v != 0).item()


@pytest.mark.parametrize(
    "invalid",
    [
        {"loops": 0},
        {"loops": -1},
        {"loops": 1.5},
        {"max_tokens": True},
        {"temperature": -1},
        {"temperature": float("nan")},
        {"top_p": 0},
        {"top_p": 1.1},
        {"spec_margin": float("nan")},
        {"spec_prob": 2},
        {"halt": "fixed", "halt_threshold": 1.5},
        {"halt_threshold": float("inf")},
    ],
)
def test_invalid_config(invalid):
    with pytest.raises(ValueError):
        GenerateConfig(**invalid).validate()
