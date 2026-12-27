# On-device baseline

Measured on this virtual Apple M5 Pro, 10 GiB unified memory, batch size 1, greedy decoding. The model is Ouro-1.4B. mlx-lm and LoopEngine use `mlx-community/Ouro-1.4B-4bit`. llama.cpp uses `BrandeisPatrick/Ouro-1.4B-Q4_K_M.gguf` and a Metal build of the unmerged `ouro-arch` branch, because upstream llama.cpp, Ollama, and LM Studio do not load the `ouro` architecture yet.

The suite is `data/edge_suite.json`: short chat turns, four GSM8K questions, four requests that share one system prefix, and one longer prefill. Numbers below are median decode tokens/s and, where the engine reports it, median time to first token.

| Engine | short chat decode | GSM8K decode | long prefill TTFT | shared-prefix TTFT |
| --- | ---: | ---: | ---: | ---: |
| mlx-lm 0.32.2 + Ouro adapter | 70.9 tok/s | 69.7 tok/s | 0.389 s | 0.114 s |
| LoopEngine | 21.3 tok/s | 12.0 tok/s | 0.550 s | 0.086 s |
| LoopEngine + radix prefix reuse | 22.0 tok/s | 12.1 tok/s | 0.535 s | 0.065 s |
| llama.cpp `ouro-arch` Metal | 3.3 tok/s | 3.4 tok/s | not separated | not separated |

llama.cpp prompt throughput on this suite was about 28–73 tok/s. Its generation rate stayed near 3 tok/s. Each `llama-cli` process reloads the model, so wall time is not comparable to the in-process engines; the table uses the rates printed by llama.cpp.

On the four GSM8K items, LoopEngine and mlx-lm both answered the first question correctly and missed the other three under a 64-token cap and an "answer with the final number only" instruction. This suite is a latency probe, not a full GSM8K score.

Radix reuse stores loop-plane KV on token edges. On the shared-prefix scenario, the first request reused 0 tokens and the next three reused 17 tokens. Their time to first token fell from about 0.086 s to about 0.044 s. Decode speed did not change, because reuse only skips the shared prefill.
