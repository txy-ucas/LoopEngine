from pathlib import Path

import mlx.core as mx
import pytest

from loopengine import Engine, GenerateConfig
from loopengine.cache import LoopKVCache
from loopengine.radix import RadixPrefixCache

TINY = Path(__file__).resolve().parents[1] / "models" / "tiny-loop"


def store(tree, tokens):
    k = mx.array(tokens, dtype=mx.float32).reshape(1, 1, -1, 1)
    tree.insert(tokens, [k], [-k])


def test_radix_multiple_edges_and_hot_leaf_eviction():
    # One float32 key and value per token. The shared prefix fits alongside
    # two continuations; the third one should displace the colder leaf only.
    tree = RadixPrefixCache(max_bytes=6 * 8)
    store(tree, [0, 1, 2, 3])
    store(tree, [0, 1, 4, 5])
    assert tree.bytes == 48
    assert tree.match([0, 1, 2, 3]).length == 4
    store(tree, [0, 1, 6, 7])
    assert tree.bytes == 48
    hit = tree.match([0, 1, 2, 3, 8])
    assert hit.keys[0].reshape(-1).tolist() == [0, 1, 2, 3]
    assert hit.values[0].reshape(-1).tolist() == [0, -1, -2, -3]
    assert tree.match([0, 1, 4, 5]).length == 2
    assert tree.match([0, 1, 6, 7]).length == 4
    store(tree, [0, 1, 6, 8])
    assert tree.match([0, 1, 6, 8]).keys[0].reshape(-1).tolist() == [0, 1, 6, 8]
    assert tree.bytes <= tree.max_bytes


def test_longer_than_budget_only_keeps_fitting_prefix():
    tree = RadixPrefixCache(max_bytes=24)
    store(tree, list(range(100)))
    assert tree.bytes == 24
    assert tree.match([0, 1, 2, 3]).length == 3
    tree.select_context(("new",))
    assert tree.bytes == 0
    assert tree.match([0]) is None


def test_exact_repeat_counts_once_and_skips_export(monkeypatch):
    engine = Engine.from_dir(TINY)
    prompt = "prefix tree"
    cfg = GenerateConfig(max_tokens=4, loops=2, reuse_prefix=True)
    exports = []
    export_span = LoopKVCache.export_span

    def record(cache, start, end):
        exports.append((start, end))
        return export_span(cache, start, end)

    monkeypatch.setattr(LoopKVCache, "export_span", record)
    first = engine.generate(prompt, cfg)
    repeat = engine.generate(prompt, cfg)
    assert first.token_ids == repeat.token_ids
    assert repeat.reused_tokens == len(prompt)
    tree = engine.prefix_cache
    assert (tree.misses, tree.hits, tree.reused_tokens) == (1, 1, len(prompt))
    longer = engine.generate(prompt + "s", cfg)
    assert longer.reused_tokens == len(prompt)
    assert exports == [(0, len(prompt)), (len(prompt), len(prompt) + 1)]


@pytest.mark.parametrize(
    "changed",
    [
        {"loops": 4},
        {"cache_policy": "kv_int8"},
        {"cache_policy": "ring", "ring_slots": 1},
        {"halt": "fixed", "halt_threshold": 1},
        {"halt": "gate", "halt_threshold": 0.75},
    ],
)
def test_incompatible_prefix_never_leaks_between_requests(changed):
    engine = Engine.from_dir(TINY)
    prompt = "Loop transformers reuse"
    fields = {"max_tokens": 3, "loops": 2}
    engine.generate(prompt, GenerateConfig(**fields, reuse_prefix=True))
    fields.update(changed)
    request = prompt + " weights"
    warm = engine.generate(request, GenerateConfig(**fields, reuse_prefix=True))
    cold = engine.generate(request, GenerateConfig(**fields))
    assert warm.reused_tokens == 0
    assert warm.token_ids == cold.token_ids


def test_nested_exact_matches_reuse_logits_even_after_edge_splits(monkeypatch):
    engine = Engine.from_dir(TINY)
    cfg = GenerateConfig(max_tokens=3, loops=2, reuse_prefix=True)
    prompts = ["alpha beta", "alpha", "alpha bravo", "a", "alphabet"]
    first = [engine.generate(p, cfg) for p in prompts]
    assert first[1].reused_tokens == len("alpha") - 1
    assert first[2].reused_tokens == len("alpha b")

    def no_prefill(*args):
        pytest.fail("a complete cached prompt should not require a forward pass")

    monkeypatch.setattr(engine, "_prefill", no_prefill)
    for prompt, result in zip(prompts, first, strict=True):
        replay = engine.generate(prompt, cfg)
        assert replay.reused_tokens == len(prompt)
        assert replay.token_ids == result.token_ids
        assert replay.cache_bytes == result.cache_bytes
    assert engine.prefix_cache.hits == sum(r.reused_tokens > 0 for r in first) + len(
        prompts
    )


def test_cache_budget_includes_prediction_and_preserves_siblings():
    cache = LoopKVCache(1, 1, 1, 5, 1, mx.float32)
    x = mx.ones((1, 1, 5, 1))
    cache.import_prefix([x], [-x])
    logits = mx.ones((1, 1, 4))
    tree = RadixPrefixCache(max_bytes=5 * 8 + logits.nbytes)
    tree.insert_cache([0, 1, 2, 3, 4], cache, logits)
    assert tree.bytes == tree.max_bytes
    assert tree.match([0, 1, 2, 3, 4], for_generation=True).logits is logits
    tree.insert_cache([0, 1, 2, 3, 5], cache, logits)
    assert tree.bytes == tree.max_bytes
    assert tree.match([0, 1, 2, 3, 4]).length == 4
    assert tree.match([0, 1, 2, 3, 5], for_generation=True).logits is logits
    tree = RadixPrefixCache(max_bytes=5 * 8)
    tree.insert_cache([0, 1, 2, 3, 4], cache, logits)
    assert tree.bytes == tree.max_bytes
    hit = tree.match([0, 1, 2, 3, 4], for_generation=True)
    assert hit.length == 4 and hit.logits is None
