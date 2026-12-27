"""On-device style benchmark for LoopEngine, mlx-lm, and llama.cpp."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_suite() -> dict:
    suite = json.loads((ROOT / "data" / "edge_suite.json").read_text())
    gsm = json.loads((ROOT / "data" / "gsm8k_edge.json").read_text())
    for scenario in suite["scenarios"]:
        if scenario["id"] == "gsm8k":
            scenario["prompts"] = [
                item["question"] + "\nAnswer with the final number only."
                for item in gsm
            ]
            scenario["answers"] = [item["answer"] for item in gsm]
        if scenario["id"] == "shared_prefix":
            prefix = scenario["prefix"]
            scenario["prompts"] = [prefix + prompt for prompt in scenario["prompts"]]
    return suite


def _final_number(text: str) -> str | None:
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return nums[-1] if nums else None


def run_loopengine(suite: dict, reuse: bool) -> dict:
    from loopengine.config import GenerateConfig
    from loopengine.runtime import Engine

    engine = Engine.from_dir(ROOT / "models" / "hf" / "ouro-1.4b-4bit")
    # Warm the Metal kernels once.
    engine.generate("Hello", GenerateConfig(max_tokens=2, loops=4, seed=0))
    return _run_suite(
        suite,
        lambda prompt, max_tokens, chat: _loop_one(engine, prompt, max_tokens, chat, reuse),
        engine_name="loopengine-reuse" if reuse else "loopengine",
    )


def _loop_one(engine, prompt, max_tokens, chat, reuse):
    from loopengine.config import GenerateConfig

    result = engine.generate(
        prompt,
        GenerateConfig(
            max_tokens=max_tokens,
            loops=4,
            cache_policy="full",
            temperature=0.0,
            seed=0,
            reuse_prefix=reuse,
            stop_on_eos=True,
        ),
        chat=chat,
    )
    return {
        "text": result.text,
        "prompt_tokens": result.prompt_tokens,
        "generated_tokens": result.generated_tokens,
        "ttft_s": result.prefill_s,
        "decode_tok_s": result.decode_tok_s,
        "reused_tokens": result.reused_tokens,
    }


def run_mlx(suite: dict) -> dict:
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(str(ROOT / "models" / "hf" / "ouro-1.4b-4bit"))
    sampler = make_sampler(temp=0.0)

    def one(prompt, max_tokens, chat):
        text = prompt
        if chat and getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )
        t0 = time.perf_counter()
        pieces = []
        first = None
        prompt_tokens = None
        for response in stream_generate(model, tokenizer, text, max_tokens=max_tokens, sampler=sampler):
            if first is None:
                first = time.perf_counter()
                prompt_tokens = response.prompt_tokens
            pieces.append(response.text)
        end = time.perf_counter()
        ttft = (first or end) - t0
        decode_s = max(end - (first or end), 1e-6)
        decode_n = max(len(pieces) - 1, 0)
        return {
            "text": "".join(pieces),
            "prompt_tokens": prompt_tokens,
            "generated_tokens": len(pieces),
            "ttft_s": ttft,
            "decode_tok_s": decode_n / decode_s if decode_n else 0.0,
            "reused_tokens": 0,
        }

    one("Hello", 2, False)
    return _run_suite(suite, one, engine_name="mlx-lm")


def run_llama(suite: dict) -> dict:
    binary = Path("/tmp/engines/llama-ouro/build/bin/llama-cli")
    model = ROOT / "models" / "gguf" / "Ouro-1.4B-Q4_K_M.gguf"

    def one(prompt, max_tokens, chat):
        cmd = [
            str(binary),
            "-m",
            str(model),
            "-p",
            prompt,
            "-n",
            str(max_tokens),
            "-ngl",
            "99",
            "--temp",
            "0",
            "--no-display-prompt",
            "-st",
        ]
        if not chat:
            cmd.append("--no-jinja")
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        text = proc.stdout
        prompt_tps = _find_rate(text, "Prompt")
        gen_tps = _find_rate(text, "Generation")
        return {
            "text": text[-400:],
            "prompt_tokens": None,
            "generated_tokens": max_tokens,
            "ttft_s": None,
            "decode_tok_s": gen_tps,
            "prompt_tok_s": prompt_tps,
            "wall_s": wall,
            "reused_tokens": 0,
            "returncode": proc.returncode,
        }

    one("Hello", 2, False)
    return _run_suite(suite, one, engine_name="llama.cpp")


def _find_rate(text: str, label: str) -> float | None:
    match = re.search(label + r":\s*([0-9.]+)\s*t/s", text)
    return float(match.group(1)) if match else None


def _run_suite(suite, one, engine_name: str) -> dict:
    scenarios = []
    for scenario in suite["scenarios"]:
        rows = []
        for index, prompt in enumerate(scenario["prompts"]):
            row = one(prompt, scenario["max_tokens"], scenario.get("chat", False))
            row["prompt"] = prompt
            if scenario.get("answers"):
                row["expected"] = scenario["answers"][index]
                row["got"] = _final_number(row["text"])
                row["correct"] = row["got"] == scenario["answers"][index]
            rows.append(row)
            print(
                f"{engine_name} {scenario['id']}[{index}] "
                f"ttft={row.get('ttft_s')} decode={row.get('decode_tok_s')} "
                f"reuse={row.get('reused_tokens')}",
                flush=True,
            )
        scenarios.append({"id": scenario["id"], "rows": rows})
    return {"engine": engine_name, "scenarios": scenarios}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["loopengine", "loopengine-reuse", "mlx-lm", "llama.cpp"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    suite = load_suite()
    if args.engine == "loopengine":
        report = run_loopengine(suite, reuse=False)
    elif args.engine == "loopengine-reuse":
        report = run_loopengine(suite, reuse=True)
    elif args.engine == "mlx-lm":
        report = run_mlx(suite)
    else:
        report = run_llama(suite)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
