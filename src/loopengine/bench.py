"""Measure loop cost and cache policies on this Mac."""

from __future__ import annotations

from statistics import median

from loopengine.config import CACHE_POLICIES, GenerateConfig
from loopengine.device import device_report
from loopengine.runtime import Engine


def run_bench(
    engine: Engine,
    prompt: str,
    max_tokens: int = 32,
    loops: int | None = None,
    *,
    policy: str | None = None,
    ring_slots: int = 2,
    halt: str = "off",
    halt_threshold: float = 1.0,
    repeat: int = 1,
) -> dict:
    if repeat < 1:
        raise ValueError("repeat must be >= 1")
    depth = loops if loops is not None else engine.model.default_loops

    def measure(name: str, n: int) -> dict:
        cfg = GenerateConfig(
            max_tokens=max_tokens,
            loops=n,
            cache_policy=name,
            ring_slots=ring_slots,
            halt=halt,
            halt_threshold=halt_threshold,
        )
        # Warm exactly the graph shape used by the timed requests.
        engine.generate(prompt, cfg)
        runs = [engine.generate(prompt, cfg) for _ in range(repeat)]
        result = runs[-1]
        return {
            "prefill_s": round(median(r.prefill_s for r in runs), 4),
            "decode_tok_s": round(median(r.decode_tok_s for r in runs), 2),
            "cache_bytes": result.cache_bytes,
            "allocated_cache_bytes": result.allocated_cache_bytes,
            "generated_tokens": result.generated_tokens,
            "text": result.text[:80],
        }

    policies = (policy,) if policy else CACHE_POLICIES
    rows = [{"policy": name, **measure(name, depth)} for name in policies]
    sweep_policy = policy or "full"
    sweep = []
    for n in range(1, depth + 1):
        if n == depth:
            row = next(row for row in rows if row["policy"] == sweep_policy)
        else:
            row = measure(sweep_policy, n)
        sweep.append({"loops": n, **{k: v for k, v in row.items() if k not in ("policy", "text")}})
    return {
        "device": device_report(),
        "repeat": repeat,
        "policies": rows,
        "loop_sweep_policy": sweep_policy,
        "loop_sweep": sweep,
    }
