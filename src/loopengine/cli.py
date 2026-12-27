"""Command line for the loop-native Mac inference engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from loopengine.bench import run_bench
from loopengine.config import GenerateConfig
from loopengine.device import device_report, memory_bytes
from loopengine.runtime import Engine
from loopengine.server import serve
from loopengine.train import train_tiny

ROOT = Path(__file__).resolve().parents[2]
TINY_DIR = ROOT / "models" / "tiny-loop"
HF_DIR = ROOT / "models" / "hf"
CORPUS = ROOT / "data" / "tiny_corpus.txt"

PRESETS = {
    "ouro-1.4b-4bit": "mlx-community/Ouro-1.4B-4bit",
    "ouro-1.4b": "ByteDance/Ouro-1.4B",
    "huginn-0125": "tomg-group-umd/huginn-0125",
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="loopengine", description="Loop-native inference for Apple silicon")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="print Apple silicon and Metal status")

    p_train = sub.add_parser("train-tiny", help="train the built-in looped model")
    p_train.add_argument("--steps", type=int, default=6000)
    p_train.add_argument("--out", type=Path, default=TINY_DIR)

    p_pull = sub.add_parser("pull", help="download a looped checkpoint")
    p_pull.add_argument("name", choices=sorted(PRESETS))

    p_gen = sub.add_parser("generate", help="generate text")
    _add_runtime_flags(p_gen)
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--chat", action="store_true")
    p_gen.add_argument("--max-tokens", type=int, default=64)
    p_gen.add_argument("--temperature", type=float, default=0.0)
    p_gen.add_argument("--seed", type=int, default=0)
    p_gen.add_argument("--reuse-prefix", action="store_true")

    p_bench = sub.add_parser("bench", help="compare cache policies and loop depth")
    _add_runtime_flags(p_bench)
    p_bench.add_argument("--prompt", default="Looped transformers reuse the same weights.")
    p_bench.add_argument("--max-tokens", type=int, default=24)

    p_serve = sub.add_parser("serve", help="serve a local OpenAI-compatible API")
    _add_runtime_flags(p_serve)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)

    args = parser.parse_args(argv)
    if args.cmd == "doctor":
        print(json.dumps(device_report(), indent=2))
        return
    if args.cmd == "train-tiny":
        stats = train_tiny(CORPUS, args.out, steps=args.steps)
        print(json.dumps(stats, indent=2))
        return
    if args.cmd == "pull":
        _pull(args.name)
        return

    engine = _load_engine(args.model)
    if args.cmd == "generate":
        cfg = GenerateConfig(
            max_tokens=args.max_tokens,
            loops=args.loops,
            cache_policy=args.cache,
            ring_slots=args.ring_slots,
            halt=args.halt,
            halt_threshold=args.halt_threshold,
            temperature=args.temperature,
            seed=args.seed,
            reuse_prefix=args.reuse_prefix,
        )
        result = engine.generate(args.prompt, cfg, chat=args.chat)
        print(result.text)
        print(
            f"\n[{result.prompt_tokens} prompt tok, {result.generated_tokens} gen tok, "
            f"prefill {result.prefill_s:.3f}s, decode {result.decode_tok_s:.2f} tok/s, "
            f"cache {result.cache_bytes/1e6:.2f} MB, mean loops {result.mean_loops:.2f}]",
            flush=True,
        )
        return
    if args.cmd == "bench":
        report = run_bench(engine, args.prompt, max_tokens=args.max_tokens, loops=args.loops)
        print(json.dumps(report, indent=2))
        return
    if args.cmd == "serve":
        serve(engine, host=args.host, port=args.port)


def _add_runtime_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=str(TINY_DIR), help="model directory, or tiny / ouro-1.4b-4bit")
    parser.add_argument("--loops", type=int, default=None)
    parser.add_argument("--cache", default="full", choices=["full", "decode_last", "ring", "kv_int8"])
    parser.add_argument("--ring-slots", type=int, default=4)
    parser.add_argument("--halt", default="off", choices=["off", "gate", "latent", "fixed"])
    parser.add_argument("--halt-threshold", type=float, default=1.0)


def _load_engine(model: str) -> Engine:
    path = _resolve_model(model)
    if not (path / "config.json").exists():
        raise SystemExit(f"model not found at {path}. Run: loopengine train-tiny")
    return Engine.from_dir(path)


def _resolve_model(model: str) -> Path:
    if model in ("tiny", "tiny-loop"):
        return TINY_DIR
    if model in PRESETS:
        local = HF_DIR / model
        if not (local / "config.json").exists():
            _pull(model)
        return local
    return Path(model)


def _pull(name: str) -> Path:
    repo = PRESETS[name]
    dest = HF_DIR / name
    if name == "huginn-0125" and memory_bytes() and memory_bytes() < 20 * 1024**3:
        print("Huginn-0125 weights are about 15 GB; this Mac may not have enough unified memory.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo, local_dir=str(dest))
    print(f"saved {repo} -> {dest}")
    return dest


if __name__ == "__main__":
    main()
