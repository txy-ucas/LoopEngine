"""Prefill, decode, and sampling on top of a looped model."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx

from loopengine.config import GenerateConfig
from loopengine.model import LoopModel, load_model
from loopengine.radix import RadixPrefixCache
from loopengine.tokenizer import load_tokenizer


@dataclass
class GenerateResult:
    text: str
    token_ids: list[int]
    prompt_tokens: int
    generated_tokens: int
    prefill_s: float
    decode_s: float
    loops: int
    cache_policy: str
    cache_bytes: int
    mean_loops: float
    halt_count: int
    reused_tokens: int = 0
    extras: dict = field(default_factory=dict)

    @property
    def decode_tok_s(self) -> float:
        if self.decode_s <= 0 or self.generated_tokens == 0:
            return 0.0
        return self.generated_tokens / self.decode_s


class Engine:
    def __init__(self, model: LoopModel, tokenizer, model_dir: Path | None = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_dir = model_dir
        self.prefix_cache = RadixPrefixCache()

    @classmethod
    def from_dir(cls, model_dir: str | Path, tokenizer_kind: str | None = None) -> "Engine":
        model_dir = Path(model_dir)
        model = load_model(model_dir)
        kind = tokenizer_kind or ("byte" if model.config.get("tokenizer") == "byte" else "hf")
        tokenizer = load_tokenizer(model_dir if kind == "hf" else None, kind)
        return cls(model, tokenizer, model_dir)

    def generate(self, prompt: str, config: GenerateConfig | None = None, chat: bool = False) -> GenerateResult:
        config = config or GenerateConfig()
        config.validate()
        mx.random.seed(config.seed)
        text = self.tokenizer.apply_chat(prompt) if chat else prompt
        ids = self.tokenizer.encode(text)
        if not ids:
            raise ValueError("prompt produced no tokens")
        loops = config.loops or self.model.default_loops
        max_seq = len(ids) + config.max_tokens + 1
        cache = self.model.make_cache(max_seq, config.cache_policy, loops, config.ring_slots)

        reused = 0
        prefill_ids = ids
        if config.reuse_prefix and len(ids) > 1:
            hit = self.prefix_cache.match(ids)
            # The last prompt token still has to run, otherwise there are no logits.
            if hit is not None and hit.length >= len(ids):
                hit = self.prefix_cache.match(ids[:-1])
            if hit is not None and 0 < hit.length < len(ids):
                cache.import_prefix(hit.keys, hit.values)
                prefill_ids = ids[hit.length :]
                reused = hit.length

        t0 = time.perf_counter()
        logits, loops_ran, halts = self._prefill(prefill_ids, cache, loops, config)
        mx.eval(logits)
        prefill_s = time.perf_counter() - t0
        if config.reuse_prefix:
            keys, values = cache.export_span(0, len(ids))
            self.prefix_cache.insert(ids, keys, values)
        cache.begin_decode()

        generated: list[int] = []
        decode_loops = loops_ran
        t1 = time.perf_counter()
        next_id = _sample(logits[0, -1], config)
        for _ in range(config.max_tokens):
            generated.append(next_id)
            if config.stop_on_eos and self.tokenizer.eos_id is not None and next_id == self.tokenizer.eos_id:
                break
            step = mx.array([[next_id]], dtype=mx.int32)
            logits, stats = self.model.forward(
                step, cache, loops, halt=config.halt, halt_threshold=config.halt_threshold
            )
            mx.eval(logits)
            decode_loops += stats.loops_ran
            halts += int(stats.halted)
            next_id = _sample(logits[0, -1], config)
        decode_s = time.perf_counter() - t1
        steps = max(1, 1 + max(0, len(generated) - 1))
        return GenerateResult(
            text=self.tokenizer.decode(generated),
            token_ids=generated,
            prompt_tokens=len(ids),
            generated_tokens=len(generated),
            prefill_s=prefill_s,
            decode_s=decode_s,
            loops=loops,
            cache_policy=config.cache_policy,
            cache_bytes=cache.memory_bytes(),
            mean_loops=decode_loops / steps,
            halt_count=halts,
            reused_tokens=reused,
        )

    def _prefill(self, ids: list[int], cache, loops: int, config: GenerateConfig):
        chunk = config.prefill_chunk
        logits = None
        loops_ran = 0
        halts = 0
        for start in range(0, len(ids), chunk):
            piece = mx.array([ids[start : start + chunk]], dtype=mx.int32)
            logits, stats = self.model.forward(
                piece, cache, loops, halt=config.halt, halt_threshold=config.halt_threshold
            )
            mx.eval(logits)
            loops_ran += stats.loops_ran
            halts += int(stats.halted)
        return logits, loops_ran, halts


def _sample(logits: mx.array, config: GenerateConfig) -> int:
    if config.temperature <= 0:
        return int(mx.argmax(logits).item())
    scaled = logits.astype(mx.float32) / config.temperature
    if config.top_p < 1.0:
        scaled = _top_p_filter(scaled, config.top_p)
    probs = mx.softmax(scaled, axis=-1)
    return int(mx.random.categorical(mx.log(probs + 1e-12)).item())


def _top_p_filter(logits: mx.array, top_p: float) -> mx.array:
    order = mx.argsort(-logits)
    sorted_logits = logits[order]
    probs = mx.softmax(sorted_logits, axis=-1)
    cdf = mx.cumsum(probs, axis=-1)
    cutoff = cdf > top_p
    # Keep the first token that crosses the nucleus, mask the rest.
    cutoff = mx.concatenate([mx.array([False]), cutoff[:-1]])
    sorted_logits = mx.where(cutoff, mx.array(-1e9, dtype=sorted_logits.dtype), sorted_logits)
    restored = mx.zeros_like(sorted_logits)
    restored[order] = sorted_logits
    return restored
