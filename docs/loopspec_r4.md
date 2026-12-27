# Round 4 host depth-1 speculation

Ouro-1.4B-4bit, batch size 1, greedy. The main path stays host-driven depth 1. Device-side `mx.where` speculation and depth 2 stay off. Every speculative row matched the compiled greedy baseline token for token. `pytest -q tests/test_engine.py` passed 13 tests.

## Step profile

Measured on the rewrite prompt after warmup. Baseline compiled decode is 15.47 ms per token, about 3.87 ms per loop. One compiled branch loop costs:

| Active batch | Loop planes read and written | Step ms |
| --- | ---: | ---: |
| 1 | 24 | 4.08 |
| 2 | 48 | 4.69 |
| 3 | 72 | 6.23 |
| 4 | 96 | 6.55 |

Batch 4 is 2.47 ms slower than batch 1. Compile already covers the forward and KV update, bucketed by active batch 1/2/3/4. Python graph build is about 0.2 ms, and gathering or scattering plane lists is under 0.1 ms. Attention and writes use the allocated capacity, 61 positions on this prompt. Slicing attention to the live prefix did not reduce the step time.

Ablation of the compiled loop:

| Variant | Batch 1 ms | Batch 4 ms |
| --- | ---: | ---: |
| Full loop | 4.02 | 6.48 |
| No KV write | 3.28 | 4.93 |
| No SDPA | 3.54 | 5.58 |

Of the batch-4 gap, about 0.8 ms is the extra KV writes across four loop planes, about 0.4 ms is the extra SDPA, and the rest is quantized GEMM and MLP scaling from batch 1 to batch 4. The step is already compiled, so the missing 2.5 ms is GPU work, not an uncompiled fallback.

## Draft prefix reads

The verifying branch still runs aligned loop planes. Mature-V and Deep K/V are side probes used only to sample the draft. Replacing the verifying loop-0 read changed greedy tokens, so that shortcut is not used.

| Mode | short chat | GSM8K | shared prefix | long prefill | Japan | rewrite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned host | 83.4 | 95.4 | 85.1 | 109.5 | 99.3 | 72.3 |
| Mature-V | 33.7 | 35.6 | 57.4 | 27.2 | 35.8 | 34.2 |
| Deep K/V | 49.4 | 51.8 | 57.0 | 28.8 | 49.1 | 53.6 |

Japan acceptance stayed 0.88 on the aligned path and fell to 0.125 with Mature-V and 0.625 with Deep K/V. Rewrite acceptance was 0.60 aligned, 0.10 Mature-V, and 0.60 Deep K/V. The extra probe loop costs more than the draft change returns, so aligned reads stay the default.

## Confidence gate

The draft token, top-1 probability, and top1-top2 margin are read back in one `mx.eval`. If the margin is below 0.02, the next shallow branch is not started and the current token finishes the remaining loops. Committed tokens still come from full-depth greedy verification.

Same-run suite, tok/s:

| Prompt | baseline | host depth 1 | gate margin 0.02 |
| --- | ---: | ---: | ---: |
| short chat mean | 71.3 | 83.1 | 94.5 |
| Japan | 70.7 | 97.6 | 108.6 |
| rewrite | 71.7 | 73.3 | 89.2 |
| GSM8K mean | 70.2 | 92.3 | 90.6 |
| shared prefix mean | 62.6 | 84.4 | 124.1 |
| long prefill | 74.1 | 105.3 | 107.4 |

Rewrite acceptance is 0.60 and 0.40 tokens per step on both host and gated runs. The gate skipped 5 rewrite drafts. Three repeated rewrite runs were baseline 71.2–72.5, host 66.8–73.3, and margin 0.02 at 91.1–92.3 tok/s. Host rewrite can still fall below baseline; the margin gate stayed above it.

GSM8K prompt 1 fell from host 106.7 to gated 79.8 because acceptance fell from 1.00 to 0.50. It remains above the 68.8 baseline. No gated prompt was below its baseline in this run. Host GSM8K prompt 0 was 70.0 against a 71.6 baseline.

## Next bottleneck

The remaining limit is batch-4 loop latency, 6.55 ms versus 4.08 ms for batch 1, plus low-acceptance prompts that still spend steps on drafts the gate does not catch. Rewrite still needs 25 recurrent steps for 10 verified tokens. Early exit was not enabled.
