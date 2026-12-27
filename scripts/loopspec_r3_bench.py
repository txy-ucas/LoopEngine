"""Round 3 edge-suite comparison for device-side depth-1 speculation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import mlx.core as mx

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
        "baseline": GenerateConfig(max_tokens=1, loops=4, seed=0),
        "host_d1": GenerateConfig(max_tokens=1, loops=4, seed=0, speculate=True, second_draft=False),
        "device_k1": GenerateConfig(max_tokens=1, loops=4, seed=0, speculate=True, device_spec=True, spec_k=1),
        "device_k2": GenerateConfig(max_tokens=1, loops=4, seed=0, speculate=True, device_spec=True, spec_k=2),
        "device_k4": GenerateConfig(max_tokens=1, loops=4, seed=0, speculate=True, device_spec=True, spec_k=4),
        "device_k8": GenerateConfig(max_tokens=1, loops=4, seed=0, speculate=True, device_spec=True, spec_k=8),
    }
    # Warm every compiled shape the suite will hit.
    for cfg in modes.values():
        for max_tokens in (16, 24, 64):
            warm = GenerateConfig(
                max_tokens=max_tokens,
                loops=4,
                seed=0,
                speculate=cfg.speculate,
                second_draft=False,
                device_spec=cfg.device_spec,
                spec_k=cfg.spec_k,
            )
            engine.generate("Hello there friend", warm, chat=True)

    report = {"modes": {}}
    baseline_tokens = {}
    for mode, template in modes.items():
        rows = []
        for scenario in suite["scenarios"]:
            for index, prompt in enumerate(scenario["prompts"]):
                cfg = GenerateConfig(
                    max_tokens=scenario["max_tokens"],
                    loops=4,
                    seed=0,
                    stop_on_eos=True,
                    speculate=template.speculate,
                    second_draft=False,
                    device_spec=template.device_spec,
                    spec_k=template.spec_k,
                )
                # Compile for this prompt's cache capacity before timing.
                engine.generate(prompt, cfg, chat=scenario["chat"])
                result = engine.generate(prompt, cfg, chat=scenario["chat"])
                key = f"{scenario['id']}:{index}"
                if mode == "baseline":
                    baseline_tokens[key] = result.token_ids
                match = result.token_ids == baseline_tokens[key]
                rows.append(
                    {
                        "scenario": scenario["id"],
                        "index": index,
                        "prompt": prompt[:80],
                        "tok_s": result.decode_tok_s,
                        "tokens": result.generated_tokens,
                        "match": match,
                        "acceptance": result.extras.get("acceptance_rate"),
                        "steps": result.extras.get("recurrent_steps"),
                    }
                )
                print(
                    f"{mode} {key} {result.decode_tok_s:.1f} tok/s match={match}",
                    flush=True,
                )
        report["modes"][mode] = rows

    report["profile"] = _profile(engine)
    out = ROOT / "docs" / "loopspec_r3_raw.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)


def _profile(engine) -> dict:
    from loopengine.config import GenerateConfig
    from loopengine.spec_device import flatten_state, init_state, unflatten_state
    from loopengine.spec_run import _compiled_step

    prompt = "Rewrite in plain English: KV cache stores attention keys and values."
    ids = engine.tokenizer.encode(engine.tokenizer.apply_chat(prompt))
    cfg = GenerateConfig(max_tokens=24, loops=4, seed=0)
    cache = engine.model.make_cache(len(ids) + 25, "full", 4, 4)
    logits, _, _ = engine._prefill(ids, cache, 4, cfg)
    mx.eval(logits)
    cache.begin_decode()
    cache.allocate_fixed()
    first = int(mx.argmax(logits[0, -1]).item())
    state = init_state(engine.model, cache, first, 24, engine.tokenizer.eos_id)
    arrays, meta = flatten_state(state)
    compiled = _compiled_step(engine.model, meta, 4, 1, 24, engine.tokenizer.eos_id, cache.capacity)
    for _ in range(2):
        warm = compiled(*arrays)
        mx.eval(warm)

    def run_chunk(chunk_k: int) -> dict:
        cache_local = engine.model.make_cache(len(ids) + 25, "full", 4, 4)
        logits_local, _, _ = engine._prefill(ids, cache_local, 4, cfg)
        mx.eval(logits_local)
        cache_local.begin_decode()
        cache_local.allocate_fixed()
        state_local = init_state(engine.model, cache_local, first, 24, engine.tokenizer.eos_id)
        arrays_local, meta_local = flatten_state(state_local)
        compiled_local = _compiled_step(
            engine.model, meta_local, 4, 1, 24, engine.tokenizer.eos_id, cache_local.capacity
        )
        wait = 0.0
        build = 0.0
        steps = 0
        t_all = time.perf_counter()
        pending = None
        emitted = 1
        while emitted < 24 and steps < 80:
            t0 = time.perf_counter()
            nxt = arrays_local
            for _ in range(chunk_k):
                nxt = compiled_local(*nxt)
            build += time.perf_counter() - t0
            ring_state = unflatten_state(nxt, meta_local)
            ring = mx.array(ring_state["ring"])
            emitted_arr = mx.array(ring_state["emitted"])
            finished_arr = mx.array(ring_state["finished"])
            mx.async_eval(nxt, ring, emitted_arr, finished_arr)
            if pending is not None:
                t1 = time.perf_counter()
                mx.eval(pending[0], pending[1], pending[2])
                wait += time.perf_counter() - t1
                emitted = int(pending[1].item())
                if int(pending[2].item()) == 1 or emitted >= 24:
                    break
            pending = (ring, emitted_arr, finished_arr)
            arrays_local = nxt
            steps += chunk_k
        if pending is not None:
            t1 = time.perf_counter()
            mx.eval(pending[0], pending[1], pending[2])
            wait += time.perf_counter() - t1
        total = time.perf_counter() - t_all
        return {
            "chunk_k": chunk_k,
            "total_s": total,
            "build_s": build,
            "read_wait_s": wait,
            "read_wait_frac": wait / total if total else 0.0,
            "steps_submitted": steps,
        }

    import loopengine.speculate as speculate

    host_wait = {"s": 0.0}
    original = speculate._greedy

    def timed_greedy(model, hidden):
        t0 = time.perf_counter()
        token = original(model, hidden)
        host_wait["s"] += time.perf_counter() - t0
        return token

    speculate._greedy = timed_greedy
    host = engine.generate(
        prompt,
        GenerateConfig(max_tokens=24, loops=4, seed=0, speculate=True, second_draft=False),
        chat=True,
    )
    speculate._greedy = original
    return {
        "device": [run_chunk(k) for k in (1, 2, 4, 8)],
        "host_decode_s": host.decode_s,
        "host_read_wait_s": host_wait["s"],
        "host_read_wait_frac": host_wait["s"] / host.decode_s if host.decode_s else 0.0,
    }


if __name__ == "__main__":
    main()
