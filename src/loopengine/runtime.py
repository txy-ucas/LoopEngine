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
    allocated_cache_bytes: int = 0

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
    def from_dir(cls, model_dir: str | Path, tokenizer_kind: str | None = None) -> Engine:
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

        t0 = time.perf_counter()
        reused = 0
        logits = None
        prefill_ids = ids
        # Huginn initializes a random state per chunk. Adaptive halting uses
        # the chunk's last token, and a wrapping ring overwrites earlier loops.
        # Their prefix states need not match a cold prefill of the new prompt.
        reuse = (
            config.reuse_prefix
            and self.model.family == "ouro"
            and config.halt in ("off", "fixed")
            and (config.cache_policy != "ring" or config.ring_slots >= loops)
        )
        if reuse:
            self.prefix_cache.select_context(
                (loops, config.cache_policy, config.halt, config.halt_threshold, config.prefill_chunk)
            )
            hit = self.prefix_cache.match(ids, for_generation=True)
            if hit is not None:
                cache.import_prefix(hit.keys, hit.values)
                prefill_ids = ids[hit.length :]
                reused = hit.length
                logits = hit.logits

        if logits is None:
            logits, loops_ran, halts = self._prefill(prefill_ids, cache, loops, config)
            if reuse:
                self.prefix_cache.insert_cache(ids, cache, logits)
        else:
            loops_ran = min(loops, int(config.halt_threshold)) if config.halt == "fixed" else loops
            halts = int(loops_ran < loops)
        prefill_s = time.perf_counter() - t0
        cache.begin_decode()
        if config.max_tokens == 0:
            # A zero-length request may warm the prefix tree, but must never
            # sample a first token or initialize a speculative pipeline.
            return GenerateResult(
                text="", token_ids=[], prompt_tokens=len(ids), generated_tokens=0,
                prefill_s=prefill_s, decode_s=0.0, loops=loops, cache_policy=config.cache_policy,
                cache_bytes=cache.memory_bytes(), mean_loops=0.0, halt_count=0, reused_tokens=reused,
                allocated_cache_bytes=cache.allocated_bytes(),
            )
        use_spec = (
            config.speculate
            and config.temperature <= 0
            and self.model.family == "ouro"
            and config.halt == "off"
            and config.cache_policy == "full"
            and loops > config.draft_depth
        )
        if use_spec:
            t1 = time.perf_counter()
            first = _sample(logits[0, -1], config)
            if config.device_spec:
                from loopengine.spec_run import device_decode

                generated, spec = device_decode(
                    self.model,
                    cache,
                    first,
                    config.max_tokens,
                    loops,
                    self.tokenizer.eos_id,
                    config.stop_on_eos,
                    config.draft_depth,
                    config.spec_k,
                )
            else:
                from loopengine.speculate import speculate_decode

                generated, spec = speculate_decode(
                    self.model,
                    cache,
                    first,
                    config.max_tokens,
                    loops,
                    self.tokenizer.eos_id,
                    config.stop_on_eos,
                    draft_depth=config.draft_depth,
                    second_draft=config.second_draft,
                    draft_prefix=config.draft_prefix,
                    spec_prob=config.spec_prob,
                    spec_margin=config.spec_margin,
                    spec_dynamic=config.spec_dynamic,
                )
            decode_s = time.perf_counter() - t1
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
                allocated_cache_bytes=cache.allocated_bytes(),
                mean_loops=loops,
                halt_count=halts,
                reused_tokens=reused,
                extras={
                    "acceptance_rate": spec.acceptance_rate,
                    "accepted_first": spec.accepted_first,
                    "accepted_second": spec.accepted_second,
                    "rejected": spec.rejected,
                    "verified": spec.verified,
                    "drafted": spec.drafted,
                    "recurrent_steps": spec.recurrent_steps,
                    "tokens_per_step": spec.tokens_per_step,
                    "max_branches": spec.max_branches,
                    "gated": spec.gated,
                },
            )

        compiled = None
        offset = None
        if (
            config.max_tokens > 1
            and self.model.family == "ouro"
            and config.halt == "off"
        ):
            compiled = self.model.compile_ouro_decode(cache, loops, grow=True)
            offset = mx.array(cache.offset, dtype=mx.int32)

        generated: list[int] = []
        decode_loops = loops_ran
        t1 = time.perf_counter()
        # Keep the sampled token on device and start the next forward before
        # the host waits, matching mlx-lm's async_eval decode pipeline.
        token = _sample_array(logits[0, -1], config)
        mx.async_eval(token)
        for i in range(config.max_tokens):
            next_token = None
            stats = None
            if i + 1 < config.max_tokens:
                step = token.reshape(1, 1)
                if compiled is not None:
                    if cache.offset == cache.capacity:
                        compiled = self.model.compile_ouro_decode(cache, loops, grow=True)
                    logits = cache.decode_step(compiled, step, offset)
                    offset = offset + 1
                else:
                    logits, stats = self.model.forward(
                        step, cache, loops, halt=config.halt, halt_threshold=config.halt_threshold
                    )
                next_token = _sample_array(logits[0, -1], config)
                mx.async_eval(next_token)
            next_id = int(token.item())
            generated.append(next_id)
            if config.stop_on_eos and self.tokenizer.eos_id is not None and next_id == self.tokenizer.eos_id:
                if next_token is not None:
                    # The lookahead after EOS is not a committed decode step.
                    cache.offset -= 1
                break
            if next_token is None:
                break
            decode_loops += loops if stats is None else stats.loops_ran
            halts += int(stats is not None and stats.halted)
            token = next_token
        decode_s = time.perf_counter() - t1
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
            allocated_cache_bytes=cache.allocated_bytes(),
            mean_loops=decode_loops / len(generated),
            halt_count=halts,
            reused_tokens=reused,
        )

    def _prefill(self, ids: list[int], cache, loops: int, config: GenerateConfig):
        chunk = config.prefill_chunk
        for start in range(0, len(ids), chunk):
            piece = mx.array([ids[start : start + chunk]], dtype=mx.int32)
            hidden, stats = self.model.forward_hidden(
                piece, cache, loops, halt=config.halt, halt_threshold=config.halt_threshold
            )
            if start + chunk < len(ids):
                cache._eval_storage()
        # Earlier chunks contribute only KV. Only this position predicts
        # a generated token and contributes to the per-output depth metric.
        logits = self.model.lm_head(hidden[:, -1:])
        mx.eval(logits)
        return logits, stats.loops_ran, int(stats.halted)


def _sample(logits: mx.array, config: GenerateConfig) -> int:
    token = _sample_array(logits, config)
    mx.eval(token)
    return int(token.item())


def _sample_array(logits: mx.array, config: GenerateConfig) -> mx.array:
    if config.temperature <= 0:
        return mx.argmax(logits).astype(mx.int32)
    scaled = logits.astype(mx.float32) / config.temperature
    if config.top_p < 1.0:
        scaled = _top_p_filter(scaled, config.top_p)
    probs = mx.softmax(scaled, axis=-1)
    return mx.random.categorical(mx.log(probs + 1e-12)).astype(mx.int32)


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
