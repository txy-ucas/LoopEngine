<div align="center">

# LoopEngine

**A loop-native inference engine for looped transformers on Apple silicon**

Weights are reused across loops, the KV cache is managed per loop, and depth-1 self-speculative decoding (LoopSpec) produces exactly the same greedy tokens as full-depth decode.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Apple silicon](https://img.shields.io/badge/Apple%20silicon-MLX%20%2F%20Metal-000000?logo=apple&logoColor=white)](pyproject.toml)
[![MLX](https://img.shields.io/badge/MLX-%E2%89%A5%200.30-6E56CF)](pyproject.toml)
[![Lossless greedy](https://img.shields.io/badge/greedy%20decode-lossless-047857)](docs/loopspec_r4.md)
[![Tests](https://img.shields.io/badge/tests-13%20passed%20(Round%204)-2EA44F)](tests/test_engine.py)

</div>

**Contents:** [Benchmark highlights](#benchmark-highlights) · [How it works](#how-it-works) · [Quickstart](#quickstart) · [Repository layout](#repository-layout) · [Benchmark reports](#benchmark-reports) · [Research & engineering notes](#research--engineering-notes)

---

## Benchmark highlights

On `data/edge_suite.json` (batch = 1, greedy), Round 4 LoopEngine with depth-1 LoopSpec and the margin gate reaches **94.5 tok/s** on short chat, **90.6 tok/s** on GSM8K, and **107.4 tok/s** on long prefill. The mlx-lm baseline recorded earlier on the same suite is **71.2**, **67.9**, and **69.5 tok/s**. Every speculative output matched the compiled greedy baseline token for token.

![LoopEngine vs mlx-lm benchmark](docs/assets/benchmark_vs_mlx.png)

### Decode throughput (tok/s)

| Scenario | mlx-lm 0.32.2<br>+ Ouro adapter | LoopEngine<br>compiled baseline (Round 4 run) | LoopEngine Round 4<br>(depth-1 + margin gate 0.02) | R4 vs<br>mlx-lm | R4 vs<br>R4 baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short chat (mean of 4) | 71.2 | 71.3 | **94.5** | 1.33× | 1.33× |
| Japan chat | not reported | 70.7 | **108.6** | — | 1.54× |
| Rewrite chat | not reported | 71.7 | **89.2** | — | 1.24× |
| GSM8K (mean of 4) | 67.9 | 70.2 | **90.6** | 1.33× | 1.29× |
| Shared prefix (mean of 4) | not reported | 62.6 | **124.1** | — | 1.98× |
| Long prefill | 69.5 | 74.1 | **107.4** | 1.55× | 1.45× |

<sub>Sources: mlx-lm column from [`docs/edge_baseline.md`](docs/edge_baseline.md) (median decode tok/s). Round 4 columns from [`docs/loopspec_r4.md`](docs/loopspec_r4.md) and [`docs/loopspec_r4_gate.json`](docs/loopspec_r4_gate.json) (scenario rows are means of the per-prompt values). Speedups are computed from the rounded values in this table.</sub>

<details>
<summary><b>Scope &amp; methodology</b></summary>

- **Model:** `mlx-community/Ouro-1.4B-4bit` for both mlx-lm and LoopEngine, 4 loops, `full` cache.
- **Setup:** batch size 1, greedy decoding, suite `data/edge_suite.json`: four short chat turns, four GSM8K questions, four requests sharing one system prefix, and one longer prefill (197 tokens). The on-device baseline was measured on a virtual Apple M5 Pro with 10 GiB unified memory.
- **Lossless:** Round 4 reports that every speculative row matched the compiled greedy baseline token for token. Approximate modes (`decode_last`, `kv_int8`, early exit) are not part of this comparison.
- **Two different runs:** mlx-lm was measured in the earlier on-device baseline run and was **not** re-measured alongside Round 4. Its figures are medians; the Round 4 scenario figures are means. The Round 4 compiled baseline (71.3 / 70.2 / 74.1) sits close to mlx-lm (71.2 / 67.9 / 69.5), so it is shown next to mlx-lm as a same-suite reference. mlx-lm decode for the individual Japan and rewrite prompts and for the shared-prefix scenario is not recorded in the repo.
- **Known regression inside Round 4:** the margin gate lowered GSM8K prompt 1 from 106.7 tok/s (host depth 1) to 79.8 tok/s, still above its 68.8 tok/s baseline. No gated prompt fell below its baseline in that run.
- **Not benchmarked yet:** sampling temperatures above 0, batch sizes above 1, other models (Huginn), and suffix-retrieval drafting.

</details>

### Progression across rounds

![Optimization progression across Rounds 1–4](docs/assets/optimization_progression.png)

| Scenario | Round 1 depth 1 | Round 2 depth 1 | Round 3 host depth 1 | Round 4 depth 1 + gate 0.02 |
| --- | ---: | ---: | ---: | ---: |
| Short chat | 78.7 (1.11×) | 79.0 (1.11×) | 74.6 (1.08×) | 94.5 (1.33×) |
| GSM8K | 82.4 (1.17×) | 83.0 (1.19×) | 87.4 (1.30×) | 90.6 (1.29×) |
| Shared prefix | 83.4 (1.32×) | 84.3 (1.30×) | 75.6 (1.26×) | 124.1 (1.98×) |
| Long prefill | 94.0 (1.30×) | 96.5 (1.32×) | 100.4 (1.45×) | 107.4 (1.45×) |

<sub>Each speedup is relative to the compiled baseline measured in the same round. Rounds were separate runs, so compare speedups rather than absolute tok/s across rounds. Sources: [`docs/loopspec_bench.md`](docs/loopspec_bench.md), [`docs/loopspec_r2.md`](docs/loopspec_r2.md), [`docs/loopspec_r3.md`](docs/loopspec_r3.md), [`docs/loopspec_r4.md`](docs/loopspec_r4.md).</sub>

Before speculation, the on-device baseline brought LoopEngine level with mlx-lm: short chat went from 21.3 tok/s (and about 7 tok/s after the long prefill) to 70.3 tok/s, against 71.2 tok/s for mlx-lm. The fix was a per-plane 4D KV cache that grows in steps of 256, a compiled single-token decode step, and `mx.async_eval` sampling ([`docs/edge_baseline.md`](docs/edge_baseline.md)).

---

## How it works

```mermaid
flowchart LR
    P["Prompt"] --> R{"Radix prefix<br/>KV reuse"}
    R -->|"suffix only"| PF["Chunked prefill<br/>per-loop KV planes"]
    PF --> D["Depth-1 draft<br/>shallow loop"]
    D --> G{"Margin gate<br/>top1 − top2 ≥ 0.02?"}
    G -->|"yes"| V["Full-depth greedy<br/>verification"]
    G -->|"no"| F["Finish token at<br/>full depth"]
    V --> C["Commit tokens identical<br/>to greedy baseline"]
    F --> C
    C --> D
```

- **Loop-native MLX engine.** A looped transformer applies the same stack several times per token. LoopEngine treats the loop as the execution unit: one set of weights stays in unified memory, and the cache policy is chosen separately for prefill and decode. 4-bit weights go through `quantized_matmul` without dequantizing the whole model.
- **Per-plane KV cache.** Each loop plane is a 4D buffer that grows in steps of 256 tokens, matching mlx-lm. This removed the long-context decode collapse caused by slicing a single 5D buffer.
- **Radix prefix KV reuse.** Repeated requests reuse prefix KV stored on the edges of a radix tree, and only the unmatched suffix is prefilled. On the shared-prefix scenario, median time to first token dropped from 0.066 s to 0.037 s.
- **LoopSpec depth-1 self-speculation.** A shallow loop drafts the next token and full-depth greedy verification accepts or rejects it, so committed tokens are identical to full-depth greedy decode. Side-branch KV lives in scratch slots instead of a copy of the main cache.
- **Bucketed `mx.compile`.** The compiled branch loop is bucketed by active batch 1/2/3/4. On the rewrite prompt, one compiled branch loop costs 4.08 ms at active batch 1 and 6.55 ms at active batch 4.
- **Margin gate.** The draft token, its top-1 probability, and the top1−top2 margin come back in one `mx.eval`. If the margin is below 0.02, the next shallow branch is not started and the current token finishes its remaining loops. This lifted the rewrite prompt from 73.3 tok/s (host depth 1) to 89.2 tok/s.

### Cache policies

| Policy | Behavior |
| --- | --- |
| `full` | Keeps KV for every loop and every layer; the numerical baseline |
| `decode_last` | Prefill writes every loop; decode reads and writes only the last loop. Cache drops to roughly 1/loops, and output is approximate rather than token-identical |
| `ring` | The core keeps a fixed number of slots; later loops write modulo that count |
| `kv_int8` | Symmetric int8 per token, reducing unified-memory bandwidth |

### Supported architectures

- **Ouro-style:** looped full stack, sandwich RMSNorm, RoPE, SwiGLU, optional early-exit gate. Loads `ByteDance/Ouro-1.4B` and `mlx-community/Ouro-1.4B-4bit`.
- **Huginn-style:** prelude → looped core (input re-injected each loop) → coda, interleaved RoPE, QK bias. Loads `tomg-group-umd/huginn-0125` (weights are about 15 GB and need enough unified memory).
- **Built-in tiny model:** a byte-level Ouro-style model for local training, tests, and cache-policy comparisons.

---

## Quickstart

Requires macOS on Apple silicon and Python 3.11+.

```bash
python3 -m pip install -e ".[dev]"
loopengine doctor
```

**Train and run the built-in model**

```bash
loopengine train-tiny --steps 800
loopengine generate --model tiny --prompt "Loop transformers reuse" --loops 4 --cache full
```

**Download and run Ouro 4-bit**

```bash
loopengine pull ouro-1.4b-4bit
loopengine generate --model ouro-1.4b-4bit --prompt "The looped transformer" --chat --max-tokens 64
loopengine generate --model ouro-1.4b-4bit --prompt "What is 3+5?" --reuse-prefix
```

**Compare cache policies and loop depth**

```bash
loopengine bench --model tiny --max-tokens 24
```

**Local server** (bound to `127.0.0.1` by default)

```bash
loopengine serve --model tiny --port 8080
```

Open `http://127.0.0.1:8080`. Endpoints:

| Method | Endpoint |
| --- | --- |
| `POST` | `/v1/completions` |
| `POST` | `/v1/chat/completions` |

Requests may include `loops`, `cache_policy`, `halt`, and `halt_threshold`.

### Tests

```bash
python3 -m pytest -q
```

The tests cover cache reads and writes, int8 round trips, logits agreement with and without cache, compiled decode against eager decode, speculative and gated speculative decode against greedy decode, lower cache memory with `decode_last`, radix prefix reuse, and Huginn prefill/decode. `docs/loopspec_r4.md` records `pytest -q tests/test_engine.py` passing 13 tests.

### Reproducing benchmarks

The benchmark scripts load the checkpoint from `models/hf/ouro-1.4b-4bit`, so pull it first.

```bash
# mlx-lm on the edge suite
python3 scripts/edge_bench.py --engine mlx-lm --out /tmp/edge-mlx-lm.json

# LoopEngine compiled baseline, with radix prefix reuse, or with speculation
python3 scripts/edge_bench.py --engine loopengine --out /tmp/edge-loopengine.json
python3 scripts/edge_bench.py --engine loopengine-reuse --out /tmp/edge-reuse.json
python3 scripts/edge_bench.py --engine loopengine-spec --out /tmp/edge-spec.json

# Round 4 suite comparison (writes docs/loopspec_r4_raw.json)
python3 scripts/loopspec_r4_bench.py
```

<sub>`scripts/edge_bench.py` also accepts `--engine llama.cpp` and `--profile`. Speculation is configured through `GenerateConfig` fields (`speculate`, `spec_margin`, `draft_prefix`, and others) in `src/loopengine/config.py`; the `loopengine` command line does not expose a speculation flag. The committed `scripts/loopspec_r4_bench.py` runs the margins 0.05 and 0.10; the margin 0.02 results are stored in `docs/loopspec_r4_gate.json`.</sub>

---

## Repository layout

| Path | Contents |
| --- | --- |
| `src/loopengine/` | engine (runtime, cache, radix prefix reuse, speculation, server) |
| `scripts/` | edge-suite and LoopSpec benchmark scripts |
| `tests/` | pytest suite |
| `data/` | edge suite, GSM8K edge subset, tiny-model corpus |
| `models/tiny-loop/` | trained built-in weights |
| `models/hf/` | pulled checkpoints (not committed) |
| `docs/` | benchmark reports, research notes, engineering notes |
| `docs/assets/` | benchmark charts |

## Benchmark reports

- [`docs/edge_baseline.md`](docs/edge_baseline.md): on-device baseline vs mlx-lm and llama.cpp, radix prefix reuse
- [`docs/loopspec_bench.md`](docs/loopspec_bench.md): Round 1 LoopSpec decode
- [`docs/loopspec_r2.md`](docs/loopspec_r2.md): Round 2 scratch-slot KV
- [`docs/loopspec_r3.md`](docs/loopspec_r3.md): Round 3 device-side depth-1 speculation
- [`docs/loopspec_r4.md`](docs/loopspec_r4.md): Round 4 compiled host depth-1 speculation and margin gate

## Research & engineering notes

- [`docs/research/round1_papers.md`](docs/research/round1_papers.md)
- [`docs/research/round2_papers.md`](docs/research/round2_papers.md)
- [`docs/research/round4_papers.md`](docs/research/round4_papers.md)
- [`docs/research/round5_papers.md`](docs/research/round5_papers.md)
- [`docs/agent_notes/`](docs/agent_notes/): decode gap, exceeding mlx-lm, GPU IO and KV, prefill gap
