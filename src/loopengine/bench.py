"""Measure loop cost and cache policies on this Mac."""

from __future__ import annotations

from loopengine.config import GenerateConfig
from loopengine.device import device_report
from loopengine.runtime import Engine


def run_bench(engine: Engine, prompt: str, max_tokens: int = 32, loops: int | None = None) -> dict:
    policies = ["full", "decode_last", "ring", "kv_int8"]
    rows = []
    for policy in policies:
        slots = 2 if policy == "ring" else 4
        cfg = GenerateConfig(
            max_tokens=max_tokens,
            loops=loops,
            cache_policy=policy,
            ring_slots=slots,
            temperature=0.0,
            seed=0,
            halt="off",
        )
        # Warmup keeps the first Metal compile out of the timed run.
        engine.generate(prompt, GenerateConfig(max_tokens=2, loops=loops, cache_policy=policy, ring_slots=slots, seed=0))
        result = engine.generate(prompt, cfg)
        rows.append(
            {
                "policy": policy,
                "prefill_s": round(result.prefill_s, 4),
                "decode_tok_s": round(result.decode_tok_s, 2),
                "cache_bytes": result.cache_bytes,
                "text": result.text[:80],
            }
        )
    loop_rows = []
    depth = loops or engine.model.default_loops
    for n in range(1, depth + 1):
        cfg = GenerateConfig(max_tokens=max_tokens, loops=n, cache_policy="full", temperature=0.0, seed=0)
        result = engine.generate(prompt, cfg)
        loop_rows.append(
            {
                "loops": n,
                "prefill_s": round(result.prefill_s, 4),
                "decode_tok_s": round(result.decode_tok_s, 2),
                "cache_bytes": result.cache_bytes,
            }
        )
    return {"device": device_report(), "policies": rows, "loop_sweep": loop_rows}
