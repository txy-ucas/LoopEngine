"""Measure generation with synthetic inputs, independent of the evaluation suite.

Run the same file with each checkout's src on PYTHONPATH. Each process loads
one model. Inputs are deterministic token IDs, never benchmark questions.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from statistics import median

import mlx.core as mx

from loopengine import Engine, GenerateConfig
from loopengine.device import device_report
from loopengine.radix import RadixPrefixCache


class SyntheticTokenizer:
    """Bypass text templates and tokenization to control the exact input length."""

    def __init__(self, tokens: list[int]) -> None:
        self.tokens = tokens
        self.eos_id: int | None = None

    def encode(self, _text: str) -> list[int]:
        return self.tokens

    def decode(self, _tokens: list[int]) -> str:
        return ""


def measure(engine: Engine, cfg: GenerateConfig, repeat: int) -> dict:
    def run():
        mx.synchronize()
        mx.reset_peak_memory()
        start = time.perf_counter()
        result = engine.generate("synthetic", cfg)
        mx.synchronize()
        wall_ms = 1000 * (time.perf_counter() - start)
        return result, {
            "wall_ms": wall_ms,
            "prefill_ms": 1000 * result.prefill_s,
            "decode_tok_s": result.decode_tok_s,
            "peak_mib": mx.get_peak_memory() / 2**20,
        }

    # Reusing identical shapes excludes initial compilation from warm timings.
    # For prefix reuse this first request also seeds a fresh tree.
    first, cold = run()
    samples = []
    tokens = None
    for _ in range(repeat):
        result, timings = run()
        samples.append(timings)
        if tokens is not None and tokens != result.token_ids:
            raise RuntimeError("non-deterministic greedy output within one mode")
        tokens = result.token_ids
    return {
        "cold": cold,
        "median": {k: median(sample[k] for sample in samples) for k in cold},
        "samples": samples,
        "token_ids": tokens,
        "cold_match": tokens == first.token_ids,
        "reused_tokens": result.reused_tokens,
        "cache_bytes": result.cache_bytes,
        "allocated_cache_bytes": getattr(result, "allocated_cache_bytes", None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[32, 128, 384])
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.repeat, args.tokens, *args.lengths) < 1:
        parser.error("repeat, token budget and input lengths must all be positive")
    engine = Engine.from_dir(args.model)
    vocab = engine.model.config["vocab_size"]
    report = {
        "device": device_report(),
        "model": args.model.name,
        "loops": engine.model.default_loops,
        "tokens": args.tokens,
        "repeat": args.repeat,
        "seed": args.seed,
        "rows": [],
    }
    for length in args.lengths:
        rng = random.Random(args.seed + length)
        tok = SyntheticTokenizer([rng.randrange(3, vocab) for _ in range(length)])
        engine.tokenizer = tok
        modes = {
            "full": {},
            "kv_int8": {"cache_policy": "kv_int8"},
            "speculate": {"speculate": True},
            "repeat_prefix": {"reuse_prefix": True},
            "first_eos": {"stop_on_eos": True, "max_tokens": 1024},
        }
        greedy: list[int] = []
        for mode, options in modes.items():
            engine.prefix_cache = RadixPrefixCache()
            if mode == "first_eos":
                # Simulate an early stop without choosing a favorable prompt.
                tok.eos_id = greedy[0]
            fields = {"max_tokens": args.tokens, "stop_on_eos": False, **options}
            row = measure(engine, GenerateConfig(**fields), args.repeat)
            if mode == "full":
                greedy = row["token_ids"]
            expected = greedy[:1] if mode == "first_eos" else greedy
            row.update(length=length, mode=mode, greedy_match=row["token_ids"] == expected)
            report["rows"].append(row)
            print(length, mode, round(row["median"]["wall_ms"], 2), "ms", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
