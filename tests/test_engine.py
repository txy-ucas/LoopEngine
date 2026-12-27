import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from loopengine.cache import LoopKVCache, plan_planes
from loopengine.config import GenerateConfig
from loopengine.model import load_model
from loopengine.runtime import Engine
from loopengine.tokenizer import ByteTokenizer
from loopengine.train import init_tiny_weights, save_model_dir


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny")
    save_model_dir(path, init_tiny_weights(0))
    return path


def test_plan_planes_shrinks_with_policy():
    assert plan_planes("ouro", "full", 4, 4) == 16
    assert plan_planes("ouro", "ring", 4, 4, ring_slots=2) == 8
    assert plan_planes("huginn", "full", 4, 8, prelude=2, core_layers=4, coda=2) == 2 + 32 + 2
    assert plan_planes("huginn", "ring", 4, 8, prelude=2, core_layers=4, coda=2, ring_slots=2) == 2 + 8 + 2


def test_cache_roundtrip_and_int8():
    cache = LoopKVCache(2, 1, 2, 8, 4, mx.float32, policy="full", n_layers=2, n_loops=1)
    k = mx.ones((1, 2, 3, 4))
    v = mx.ones((1, 2, 3, 4)) * 2
    got_k, got_v = cache.attend(0, k, v, 0, commit=True)
    mx.eval(got_k, got_v)
    assert got_k.shape == (1, 2, 3, 4)
    assert float(got_v[0, 0, 0, 0].item()) == 2.0

    qcache = LoopKVCache(1, 1, 1, 4, 4, mx.float32, policy="kv_int8", n_layers=1, n_loops=1)
    k = mx.array([[[[0.5, -1.0, 0.25, 0.0]]]])
    v = k * 0
    rk, _ = qcache.attend(0, k, v, 0, commit=True)
    mx.eval(rk)
    assert np.max(np.abs(np.array(rk) - np.array(k))) < 0.02


def test_cached_prefill_matches_full_forward(tiny_dir):
    model = load_model(tiny_dir)
    ids = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
    plain = model.logits_no_cache(ids, loops=4)
    cache = model.make_cache(16, "full", 4, 4)
    cached, _ = model.forward(ids, cache, loops=4)
    mx.eval(plain, cached)
    diff = float(mx.max(mx.abs(plain - cached)).item())
    assert diff < 1e-4


def test_compiled_decode_matches_eager(tiny_dir):
    model = load_model(tiny_dir)
    prompt = [3, 1, 4, 1, 5]
    ids = mx.array([prompt], dtype=mx.int32)

    eager = model.make_cache(16, "full", 3, 4)
    model.forward(ids, eager, loops=3)
    eager.begin_decode()

    compiled_cache = model.make_cache(16, "full", 3, 4)
    model.forward(ids, compiled_cache, loops=3)
    compiled_cache.begin_decode()
    step_fn = model.compile_ouro_decode(compiled_cache, 3)
    offset = mx.array(compiled_cache.offset, dtype=mx.int32)

    token = mx.array([[9]], dtype=mx.int32)
    for _ in range(3):
        eager_logits, _ = model.forward(token, eager, loops=3)
        logits, compiled_cache.keys, compiled_cache.values = step_fn(
            token, offset, compiled_cache.keys, compiled_cache.values
        )
        offset = offset + 1
        compiled_cache.advance(1)
        mx.eval(eager_logits, logits)
        diff = float(mx.max(mx.abs(eager_logits - logits)).item())
        assert diff < 1e-3
        token = mx.argmax(logits[0, -1]).reshape(1, 1).astype(mx.int32)


def test_speculate_matches_greedy_decode(tiny_dir):
    engine = Engine(load_model(tiny_dir), ByteTokenizer(), tiny_dir)
    prompt = "loop cache please"
    base = engine.generate(prompt, GenerateConfig(max_tokens=12, loops=4, seed=0, stop_on_eos=False))
    one = engine.generate(
        prompt,
        GenerateConfig(max_tokens=12, loops=4, seed=0, stop_on_eos=False, speculate=True, second_draft=False),
    )
    two = engine.generate(
        prompt,
        GenerateConfig(max_tokens=12, loops=4, seed=0, stop_on_eos=False, speculate=True, second_draft=True),
    )
    assert one.token_ids == base.token_ids
    assert two.token_ids == base.token_ids
    assert one.extras["verified"] > 0
    assert two.extras["verified"] > 0


def test_device_speculate_matches_greedy_decode(tiny_dir):
    engine = Engine(load_model(tiny_dir), ByteTokenizer(), tiny_dir)
    prompt = "loop cache please"
    base = engine.generate(prompt, GenerateConfig(max_tokens=12, loops=4, seed=0, stop_on_eos=False))
    runs = [
        engine.generate(
            prompt,
            GenerateConfig(
                max_tokens=12,
                loops=4,
                seed=0,
                stop_on_eos=False,
                speculate=True,
                device_spec=True,
                spec_k=4,
            ),
        ).token_ids
        for _ in range(3)
    ]
    assert runs[0] == base.token_ids
    assert runs[1] == runs[0]
    assert runs[2] == runs[0]


def test_japan_device_speculate_matches_greedy():
    model_dir = Path(__file__).resolve().parents[1] / "models" / "hf" / "ouro-1.4b-4bit"
    if not (model_dir / "config.json").exists():
        pytest.skip("Ouro weights are not present")
    engine = Engine.from_dir(model_dir)
    prompt = "Name the capital of Japan."
    base = engine.generate(prompt, GenerateConfig(max_tokens=24, loops=4, seed=0), chat=True)
    assert base.token_ids[:4] == [504, 3575, 282, 3085]
    runs = [
        engine.generate(
            prompt,
            GenerateConfig(max_tokens=24, loops=4, seed=0, speculate=True, device_spec=True, spec_k=4),
            chat=True,
        ).token_ids
        for _ in range(3)
    ]
    assert runs[0] == base.token_ids
    assert runs[1] == base.token_ids
    assert runs[2] == base.token_ids
    assert runs[0][4] == 314


def test_gated_speculation_matches_greedy():
    model_dir = Path(__file__).resolve().parents[1] / "models" / "hf" / "ouro-1.4b-4bit"
    if not (model_dir / "config.json").exists():
        pytest.skip("Ouro weights are not present")
    engine = Engine.from_dir(model_dir)
    for prompt in (
        "Name the capital of Japan.",
        "Rewrite in plain English: KV cache stores attention keys and values.",
    ):
        base = engine.generate(prompt, GenerateConfig(max_tokens=24, loops=4, seed=0), chat=True)
        gated = engine.generate(
            prompt,
            GenerateConfig(max_tokens=24, loops=4, seed=0, speculate=True, spec_prob=0.3),
            chat=True,
        )
        deep = engine.generate(
            prompt,
            GenerateConfig(max_tokens=24, loops=4, seed=0, speculate=True, draft_prefix="deep_kv"),
            chat=True,
        )
        assert gated.token_ids == base.token_ids
        assert deep.token_ids == base.token_ids


def test_decode_matches_full_forward(tiny_dir):
    model = load_model(tiny_dir)
    prompt = [3, 1, 4, 1, 5]
    ids = mx.array([prompt], dtype=mx.int32)
    cache = model.make_cache(16, "full", 3, 4)
    model.forward(ids, cache, loops=3)
    nxt = mx.array([[9]], dtype=mx.int32)
    decoded, _ = model.forward(nxt, cache, loops=3)
    full = model.logits_no_cache(mx.array([prompt + [9]], dtype=mx.int32), loops=3)
    mx.eval(decoded, full)
    diff = float(mx.max(mx.abs(decoded[0, -1] - full[0, -1])).item())
    assert diff < 1e-3


def test_decode_last_uses_less_cache_memory(tiny_dir):
    engine = Engine(load_model(tiny_dir), ByteTokenizer(), tiny_dir)
    prompt = "loop cache"
    full = engine.generate(prompt, GenerateConfig(max_tokens=6, loops=4, cache_policy="full", seed=0))
    compact = engine.generate(prompt, GenerateConfig(max_tokens=6, loops=4, cache_policy="decode_last", seed=0))
    assert compact.cache_bytes < full.cache_bytes
    assert compact.generated_tokens == 6
    assert len(compact.text) > 0


def test_radix_prefix_reuse_matches_cold_prefill(tiny_dir):
    engine = Engine(load_model(tiny_dir), ByteTokenizer(), tiny_dir)
    shared = "the looped transformer reuses weights. "
    first = engine.generate(
        shared + "alpha",
        GenerateConfig(max_tokens=4, loops=2, cache_policy="full", reuse_prefix=True, seed=0),
    )
    second = engine.generate(
        shared + "beta",
        GenerateConfig(max_tokens=4, loops=2, cache_policy="full", reuse_prefix=True, seed=0),
    )
    cold = Engine(load_model(tiny_dir), ByteTokenizer(), tiny_dir).generate(
        shared + "beta",
        GenerateConfig(max_tokens=4, loops=2, cache_policy="full", reuse_prefix=False, seed=0),
    )
    assert first.reused_tokens == 0
    assert second.reused_tokens == len(shared)
    assert second.token_ids == cold.token_ids


def test_generate_config_rejects_unknown_policy():
    with pytest.raises(ValueError):
        GenerateConfig(cache_policy="nope").validate()


def _write_tiny_huginn(path: Path) -> None:
    hidden = 32
    heads = 4
    inter = 64
    cfg = {
        "model_type": "huginn_raven",
        "n_embd": hidden,
        "n_heads": heads,
        "num_key_value_heads": heads,
        "n_layers_in_prelude": 1,
        "n_layers_in_recurrent_block": 1,
        "n_layers_in_coda": 1,
        "mean_recurrence": 3,
        "intermediate_size": inter,
        "norm_eps": 1e-6,
        "rope_base": 10000.0,
        "tie_embeddings": True,
        "vocab_size": 256,
        "tokenizer": "byte",
    }
    mx.random.seed(1)
    weights = {
        "transformer.wte.weight": mx.random.normal((256, hidden)) * 0.02,
        "transformer.ln_f.weight": mx.ones((hidden,)),
        "transformer.adapter.weight": mx.random.normal((hidden, hidden * 2)) * 0.02,
        "lm_head.weight": mx.random.normal((256, hidden)) * 0.02,
    }

    def add_block(prefix: str) -> None:
        weights[f"{prefix}.attn.Wqkv.weight"] = mx.random.normal((hidden * 3, hidden)) * 0.02
        weights[f"{prefix}.attn.proj.weight"] = mx.random.normal((hidden, hidden)) * 0.02
        weights[f"{prefix}.attn.qk_bias"] = mx.zeros((2, 1, heads, hidden // heads))
        weights[f"{prefix}.mlp.fc.weight"] = mx.random.normal((inter * 2, hidden)) * 0.02
        weights[f"{prefix}.mlp.proj.weight"] = mx.random.normal((hidden, inter)) * 0.02
        for n in ("norm_1", "norm_2", "norm_3", "norm_4"):
            weights[f"{prefix}.{n}.weight"] = mx.ones((hidden,))

    add_block("transformer.prelude.0")
    add_block("transformer.core_block.0")
    add_block("transformer.coda.0")
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(cfg))
    mx.eval(list(weights.values()))
    mx.save_safetensors(str(path / "model.safetensors"), weights)


def test_huginn_prefill_and_decode(tmp_path):
    model_dir = tmp_path / "huginn"
    _write_tiny_huginn(model_dir)
    model = load_model(model_dir)
    mx.random.seed(0)
    ids = mx.array([[7, 8, 9, 10]], dtype=mx.int32)
    cache = model.make_cache(12, "full", 3, 2)
    logits, stats = model.forward(ids, cache, loops=3)
    mx.eval(logits)
    assert logits.shape == (1, 4, 256)
    assert stats.loops_ran == 3
    mx.random.seed(0)
    step = mx.array([[11]], dtype=mx.int32)
    nxt, _ = model.forward(step, cache, loops=3)
    mx.eval(nxt)
    assert nxt.shape == (1, 1, 256)
    assert np.isfinite(np.array(nxt)).all()
