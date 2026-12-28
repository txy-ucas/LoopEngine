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
    assert one.reused_tokens == len(prompt)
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


def test_decode_graph_depends_only_on_layout(engine):
    import weakref

    model = engine.model
    first = model.make_cache(32, "full", 4, 4)
    first.begin_decode()
    fn = model.compile_ouro_decode(first, 4)
    ref = weakref.ref(first)
    del first
    assert ref() is None
    other = model.make_cache(32, "full", 4, 4)
    other.begin_decode()
    assert model.compile_ouro_decode(other, 4) is fn
    ring = model.make_cache(32, "ring", 4, 2)
    ring.begin_decode()
    assert model.compile_ouro_decode(ring, 4) is not fn


def test_compiled_graphs_are_bounded_and_released():
    import gc
    import weakref

    from loopengine.model import MAX_COMPILED_STEPS

    engine = Engine.from_dir(TINY)
    ref = weakref.ref(engine.model)
    for size in range(MAX_COMPILED_STEPS + 1):
        engine.model.compile_ouro_branch_loop(1, size + 1)
    assert len(engine.model._compiled) == MAX_COMPILED_STEPS
    engine.generate("sample", GenerateConfig(max_tokens=6, speculate=True))
    del engine
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("speculate", [True, False])
def test_large_budget_does_not_reserve_until_needed(engine, monkeypatch, speculate):
    from loopengine.cache import STEP, LoopKVCache

    prompt = "early stop"
    first = engine.generate(prompt, GenerateConfig(max_tokens=1))
    engine.tokenizer.eos_id = first.token_ids[0]
    seen = []
    ensure = LoopKVCache._ensure

    def capture(cache, end, **kwargs):
        ensure(cache, end, **kwargs)
        seen.append(cache.capacity)

    monkeypatch.setattr(LoopKVCache, "_ensure", capture)
    r = engine.generate(
        prompt, GenerateConfig(max_tokens=4 * STEP, speculate=speculate)
    )
    assert r.token_ids == first.token_ids
    assert max(seen) == STEP


@pytest.mark.parametrize("policy", ["full", "decode_last", "ring"])
def test_growing_compiled_decode_matches_fixed_capacity(engine, policy):
    from loopengine.cache import STEP

    model = engine.model
    tokens = mx.arange(STEP - 2)[None, :] % 256

    def run(grow):
        cache = model.make_cache(STEP + 5, policy, 3, 2)
        model.forward(tokens, cache, 3)
        cache.begin_decode()
        logits = []
        step = model.compile_ouro_decode(cache, 3, grow=grow)
        for i in range(6):
            if cache.offset == cache.capacity:
                step = model.compile_ouro_decode(cache, 3, grow=grow)
            out, cache.keys, cache.values = step(
                mx.array([[i]]), mx.array(cache.offset), cache.keys, cache.values
            )
            cache.advance(1)
            logits.append(out)
        return mx.concatenate(logits, axis=1)

    assert mx.allclose(run(True), run(False), atol=1e-3).item()


def test_compiled_int8_uses_only_quantized_buffers(engine):
    model = engine.model
    prompt = mx.array([[7, 5, 6, 2, 9]], dtype=mx.int32)
    caches = [model.make_cache(36, "kv_int8", 2, 2) for _ in range(2)]
    for cache in caches:
        model.forward(prompt, cache, 2)
        cache.begin_decode()
    compiled, eager = caches
    fn = model.compile_ouro_decode(compiled, 2)
    for token_id in [7, 0, 9]:
        token = mx.array([[token_id]], dtype=mx.int32)
        expected, _ = model.forward(token, eager, 2)
        actual = compiled.decode_step(fn, token, mx.array(compiled.offset))
        assert compiled.offset == eager.offset
        assert mx.allclose(actual, expected, atol=1e-3).item()
        assert (
            compiled.allocated_bytes() == compiled.capacity * compiled.bytes_per_token
        )
        assert all(x is None for x in compiled.keys + compiled.values)


@pytest.mark.parametrize(
    "options",
    [
        {"draft_depth": 2},
        {"spec_margin": 0.1},
        {"spec_prob": 0.25, "spec_dynamic": True},
        {"second_draft": True},
        {"device_spec": True, "spec_k": 1},
        {"device_spec": True, "spec_k": 5},
        {"device_spec": True, "spec_k": 64},
    ],
)
def test_speculation_matches_greedy_across_cache_growth(engine, options):
    prompt = "ab" * 127
    cfg = {"loops": 3, "max_tokens": 9, "stop_on_eos": False}
    greedy = engine.generate(prompt, GenerateConfig(**cfg))
    result = engine.generate(prompt, GenerateConfig(**cfg, speculate=True, **options))
    assert result.token_ids == greedy.token_ids
    assert result.cache_bytes == greedy.cache_bytes
    assert result.extras["verified"] == len(result.token_ids) - 1
    assert result.extras["tokens_per_step"] == 8 / result.extras["recurrent_steps"]


def test_device_stops_mid_window_on_eos(engine):
    prompt = "arbitrary"
    greedy = engine.generate(prompt, GenerateConfig(max_tokens=8))
    engine.tokenizer.eos_id = greedy.token_ids[-1]
    expected = engine.generate(prompt, GenerateConfig(max_tokens=11))
    result = engine.generate(
        prompt,
        GenerateConfig(max_tokens=11, speculate=True, device_spec=True, spec_k=3),
    )
    assert result.token_ids == expected.token_ids
    assert result.cache_bytes == expected.cache_bytes
