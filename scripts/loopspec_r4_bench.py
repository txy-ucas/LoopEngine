"""Round 4 edge-suite comparison for host depth-1 speculation."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_suite() -> dict:
    suite = json.loads((ROOT / "data" / "edge_suite.json").read_text())
    gsm = json.loads((ROOT / "data" / "gsm8k_edge.json").read_text())
    for scenario in suite["scenarios"]:
        if scenario["id"] == "gsm8k":
            scenario["prompts"] = [
                item["question"] + "\nAnswer with the final number only." for item in gsm
            ]
        if scenario["id"] == "shared_prefix":
            prefix = scenario["prefix"]
            scenario["prompts"] = [prefix + prompt for prompt in scenario["prompts"]]
    return suite


def main() -> None:
    from loopengine.config import GenerateConfig
    from loopengine.runtime import Engine

    engine = Engine.from_dir(ROOT / "models" / "hf" / "ouro-1.4b-4bit")
    suite = load_suite()
    modes = {
        "baseline": {},
        "host": {"speculate": True},
        "mature_v": {"speculate": True, "draft_prefix": "mature_v"},
        "deep_kv": {"speculate": True, "draft_prefix": "deep_kv"},
        "gate_m05": {"speculate": True, "spec_margin": 0.05},
        "gate_m10": {"speculate": True, "spec_margin": 0.10},
        "gate_p30": {"speculate": True, "spec_prob": 0.30},
    }
    for extra in modes.values():
        engine.generate(
            "Hello there friend",
            GenerateConfig(max_tokens=24, loops=4, seed=0, **extra),
            chat=True,
        )

    report = {}
    baseline_tokens = {}
    for mode, extra in modes.items():
        rows = []
        for scenario in suite["scenarios"]:
            for index, prompt in enumerate(scenario["prompts"]):
                cfg = GenerateConfig(
                    max_tokens=scenario["max_tokens"],
                    loops=4,
                    seed=0,
                    stop_on_eos=True,
                    second_draft=False,
                    **extra,
                )
                engine.generate(prompt, cfg, chat=scenario["chat"])
                result = engine.generate(prompt, cfg, chat=scenario["chat"])
                key = f"{scenario['id']}:{index}"
                if mode == "baseline":
                    baseline_tokens[key] = result.token_ids
                row = {
                    "scenario": scenario["id"],
                    "index": index,
                    "tok_s": result.decode_tok_s,
                    "tokens": result.generated_tokens,
                    "match": result.token_ids == baseline_tokens[key],
                    "acceptance": result.extras.get("acceptance_rate"),
                    "steps": result.extras.get("recurrent_steps"),
                    "drafted": result.extras.get("drafted"),
                    "gated": result.extras.get("gated"),
                    "tokens_per_step": result.extras.get("tokens_per_step"),
                }
                rows.append(row)
                print(
                    f"{mode} {key} {result.decode_tok_s:.1f} match={row['match']} acc={row['acceptance']}",
                    flush=True,
                )
        report[mode] = rows
    out = ROOT / "docs" / "loopspec_r4_raw.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
