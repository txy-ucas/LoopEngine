# LoopSpec decode on the edge suite

Measured on this virtual Apple M5 Pro, Ouro-1.4B-4bit, batch size 1, greedy decoding. The baseline is the compiled single-token path. Speculation uses proposal depth 1. A depth-2 residual proposal is implemented and stays token-identical. On the Japan chat prompt it raised acceptance to 1.00 and decoded at 73.5 tok/s, against 87.3 tok/s for depth 1 alone. On the rewrite prompt it also reached acceptance 1.00, and decode fell to 46.1 tok/s. The suite run therefore uses depth 1 only.

| Scenario | baseline decode | LoopSpec decode | speedup | acceptance | tokens / recurrent step |
| --- | ---: | ---: | ---: | ---: | ---: |
| short chat | 70.8 tok/s | 78.7 tok/s | 1.11× | 0.69 | 0.47 |
| GSM8K | 70.7 tok/s | 82.4 tok/s | 1.17× | 0.84 | 0.55 |
| shared prefix | 63.2 tok/s | 83.4 tok/s | 1.32× | 0.00 | 0.25 |
| long prefill | 72.4 tok/s | 94.0 tok/s | 1.30× | 1.00 | 0.83 |

Every speculative output matched the baseline text. Shared-prefix requests stopped after 2 tokens, so the one verification on each request was a rejection and the acceptance rate is not informative.

The previous short-chat and long-prefill baselines were 70.3 and 73.0 tok/s. This run's baseline is 70.8 and 72.4 tok/s.

A profile that builds the recurrent step lazily and then reads a draft token shows about 92% of speculative decode time inside that host readout. The readout waits for the shared-weight loop that was just launched. Graph construction of the batched loop is under 1 ms. On `Rewrite in plain English: KV cache stores attention keys and values.`, depth-1 acceptance was 0.65 and decode was 74.8 tok/s. On the Japan chat prompt, acceptance was 0.91 and decode was 106.7 tok/s. The compiled baseline token on the same machine was 14.9 ms.
