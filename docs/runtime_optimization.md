# Runtime and cache measurements

This comparison uses the [original revision](https://github.com/txy-ucas/LoopEngine/tree/pre-optimization-2c04ea3) and the [updated engine](https://github.com/txy-ucas/LoopEngine/commit/9d5f400). Both ran locally on the same Apple M1 Pro with 16 GiB of unified memory, macOS 27.0.1, Python 3.12.14 and MLX 0.33.0 on Metal. The checkpoint was `mlx-community/Ouro-1.4B-4bit` at revision `37fa953023756c967838d8ebea4022699ccb6d20`. All runs used four loops and batch size one.

## What to choose

- Use the default `full` cache for a reference run. The measured change in end-to-end latency ranged from an 8.6% reduction to a 0.5% increase.
- Try `--cache kv_int8` when memory limits context length. The updated path used 99 MiB of persistent KV for 256 positions, down from 291 MiB in the previous int8 implementation. Quantization can change tokens.
- Use `--reuse-prefix` in a long-lived engine for recurring prompts. Exact repeats took 9.0–14.8% less time than the original reuse implementation, including the time to generate 16 tokens.
- Measure `--speculate` on your own workload. It was slower than ordinary greedy decoding on these random inputs. Verification now keeps quantized single-token projections in groups of at most two rows to match the reduction order of greedy decoding. This adds work on wider batches.

## End-to-end latency

Each cell compares medians of six warm requests per version. Wall time includes prefix lookup, import, prefill, export, decoding and a final GPU synchronization. The input consists of random token IDs, so these times exclude text tokenization, chat templates, detokenization, model loading and HTTP overhead.

| Mode | Input tokens | Original (ms) | Updated (ms) | Change | Original MLX peak (MiB) | Updated MLX peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 32 | 627.79 | 573.95 | −8.6% | 1092.02 | 1092.02 |
| Full | 128 | 1033.75 | 1010.12 | −2.3% | 1268.38 | 1267.54 |
| Full | 384 | 2287.62 | 2299.73 | +0.5% | 1445.76 | 1439.63 |
| Int8 KV | 32 | 825.21 | 657.63 | −20.3% | 974.08 | 957.32 |
| Int8 KV | 128 | 1286.24 | 1116.33 | −13.2% | 1197.23 | 1112.50 |
| Int8 KV | 384 | 2743.42 | 2424.59 | −11.6% | 1517.83 | 1327.07 |
| Repeated prompt | 32 | 463.43 | 394.93 | −14.8% | 858.33 | 834.58 |
| Repeated prompt | 128 | 447.41 | 407.27 | −9.0% | 1074.72 | 978.58 |
| Repeated prompt | 384 | 525.81 | 450.44 | −14.3% | 1650.76 | 1362.59 |
| Host speculation | 32 | 648.85 | 682.43 | +5.2% | 1092.02 | 1092.02 |
| Host speculation | 128 | 1332.88 | 1343.46 | +0.8% | 1268.38 | 1267.54 |
| Host speculation | 384 | 2648.84 | 2551.68 | −3.7% | 1445.76 | 1439.63 |
| First token is EOS | 32 | 236.78 | 219.22 | −7.4% | 1737.88 | 1244.22 |
| First token is EOS | 128 | 653.47 | 628.16 | −3.9% | 1788.88 | 1346.63 |
| First token is EOS | 384 | 1915.91 | 1827.51 | −4.6% | 2040.88 | 1515.58 |

Full, int8, repeated prompt and ungated host speculation generate exactly 16 tokens. The last three rows isolate early stopping by assigning EOS to the first greedy prediction with a 1,024-token budget. MLX peak includes model weights, KV and temporary tensors tracked by MLX. The script resets peak tracking before each request. OS process memory can differ.

The [raw samples](runtime_samples.csv) include every run. Sample 0 is the first request for a mode in that process and primes the prefix tree for repeats. Samples 1–3 contribute to the medians. Original and updated builds ran in four separate processes in the order original, updated, updated, original. Each length uses one sequence, shared across all passes. This measures repeatability on a few shapes. Small changes can fall within run-to-run noise. Random IDs do not estimate how often a draft will be accepted in a conversation.

## Where memory and time went

The old int8 path kept both dense buffers and quantized buffers. The updated one keeps int8 vectors and float32 scales, reconstructing temporary attention inputs inside the compiled step. The following fixed-capacity allocations were checked with `cache.allocated_bytes()` and the change in `mx.get_active_memory()` after materialization.

| Four loops, 256 positions | Dense KV (MiB) | Original int8 KV (MiB) | Updated int8 KV (MiB) |
| --- | ---: | ---: | ---: |
| Tiny, float32 | 8 | 10.125 | 2.125 |
| Ouro 1.4B, bfloat16 | 192 | 291 | 99 |

For Ouro, 96 planes × 2 vectors × 16 heads × 256 positions × (128 bytes + 4 scale bytes) gives 99 MiB. Eliminating the dense duplicate saves 192 MiB, or 66.0% of the old int8 allocation. Live KV is reported separately as `cache_bytes`. Neither KV field includes model weights, the reusable prefix tree or scratch space.

The regular and host-speculative paths grow decode capacity in steps of up to 256 positions. This avoids reserving the entire generation budget when a request ends early. Experimental device speculation still needs a fixed capacity. Each model keeps up to 32 compiled functions, with request buffers passed explicitly.

During generation only the final prompt position passes through the vocabulary projection. Full-sequence forward remains available for training and comparisons. Exact prompt hits can use cached final logits, including when sampling with a new temperature. The tree counts those logits against its byte budget. A partial hit reuses KV and processes the suffix. Chunk boundaries and floating-point rounding can affect partial reuse. Huginn, adaptive halting and a wrapping ring bypass reuse because their prefix states may depend on the request.

The updated `prefill_s` includes prefix handling. The previous timer omitted the import and export work, so use wall time for cross-version prefix comparisons. The engine's `decode_tok_s` counts all generated tokens, including the first prediction from prefill. Avoid comparing it directly to tools that exclude the first token.

## Correctness checks

The performance script generates inputs from a seed and reads no evaluation files. No prompts, answer keys, test splits or task-specific thresholds enter the runtime. The existing data, benchmark scripts, model weights and original test file are unchanged.

- Full-cache outputs agreed across versions for all three synthetic input lengths. In both updated passes, repeated prompts and host speculation agreed with full-cache decoding. The previous repeated-prompt path diverged from its first request at one length. Int8 agreed with the previous int8 implementation on these inputs and differed from dense KV.
- After the runtime changes, a separate acceptance check used the existing 13 prompts with their original limits. Updated greedy, ungated host speculation and the historical 0.02 margin setting each matched the original greedy output on all 177 generated tokens. The previous ungated host path matched 12 of 13 sequences. These are parity checks, not evidence of improved answer quality.
- A separate run on the built-in tiny model compared 72 random inputs across four host speculation configurations, including alternative drafts and several loop depths. All 288 comparisons matched greedy output.
- The full test suite passed on MLX 0.30.0 and 0.33.0 with the optional Ouro checkpoint installed. Huginn coverage uses a small fixture. A full Huginn checkpoint was not benchmarked.

## Reproduce

From the updated checkout, install the project and make the original source available alongside it. Both versions use the same model directory. Check the revision of the downloaded checkpoint if reproducing these measurements exactly.

```bash
python3 -m pip install -e ".[dev]"
loopengine pull ouro-1.4b-4bit
git worktree add --detach ../LoopEngine-original pre-optimization-2c04ea3
python3 -m pytest -q
```

Run the [same driver](../scripts/runtime_bench.py) against both source directories. Change the seed or lengths to sample other inputs.

```bash
for pass in original-1 updated-1 updated-2 original-2
do
  src="$PWD/src"
  if [[ "$pass" == original-* ]]; then
    src="$PWD/../LoopEngine-original/src"
  fi
  PYTHONPATH="$src" python3 scripts/runtime_bench.py \
    --model models/hf/ouro-1.4b-4bit --seed 18667121 \
    --lengths 32 128 384 --tokens 16 --repeat 3 --out "results/$pass.json"
done
```

Each JSON report has one row per length and mode, with the first request, all timed samples, output IDs and equality checks. Pool the six `samples` entries per version and take the median of each metric. The detached worktree above also lets you inspect the original version without changing your current branch.
