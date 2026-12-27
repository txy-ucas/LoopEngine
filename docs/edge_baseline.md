# On-device baseline

Measured on this virtual Apple M5 Pro, 10 GiB unified memory, batch size 1, greedy decoding. The model is Ouro-1.4B. mlx-lm and LoopEngine use `mlx-community/Ouro-1.4B-4bit`. llama.cpp uses `BrandeisPatrick/Ouro-1.4B-Q4_K_M.gguf` and a Metal build of the unmerged `ouro-arch` branch, because upstream llama.cpp, Ollama, and LM Studio do not load the `ouro` architecture yet.

The suite is `data/edge_suite.json`: short chat turns, four GSM8K questions, four requests that share one system prefix, and one longer prefill. Numbers below are median decode tokens/s and, where the engine reports it, median time to first token.

| Engine | short chat decode | GSM8K decode | long prefill decode | long prefill TTFT | shared-prefix TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| mlx-lm 0.32.2 + Ouro adapter | 71.2 tok/s | 67.9 tok/s | 69.5 tok/s | 0.392 s | 0.113 s |
| LoopEngine | 70.3 tok/s | 68.0 tok/s | 73.0 tok/s | 0.362 s | 0.066 s |
| LoopEngine + radix prefix reuse | 71.4 tok/s | 70.4 tok/s | 71.3 tok/s | 0.364 s | 0.037 s |
| llama.cpp `ouro-arch` Metal | 2.8 tok/s | 3.3 tok/s | 3.5 tok/s | not separated | not separated |

The previous LoopEngine baseline on this suite was 21.3 tok/s for short chat and about 7 tok/s after the long prefill. The gap was the KV layout. Each decode token wrote 96 loop planes through slices of one 5D buffer, and that write cost grew with the allocated sequence capacity. `generate()` set that capacity to prompt length plus the token budget, so a longer prompt slowed every later token. Each plane is now a 4D buffer that grows in steps of 256, matching mlx-lm. Single-token Ouro decode is a compiled step: cache buffers are inputs and outputs, because `mx.compile` cannot keep the eager in-place cache updates. The decode loop also samples on device and starts the next token with `mx.async_eval`.

`python3 scripts/edge_bench.py --profile --out /tmp/edge-profile.json` splits the eager path, before compile and async sampling. After the cache change, a 6-token prompt spent 1.3 ms building the graph and 15.3 ms in `mx.eval` (60.3 tok/s). The 197-token long prefill spent 1.3 ms building and 15.1 ms in `mx.eval` (61.3 tok/s). The same mlx-lm prompts decoded at 69.0 and 68.3 tok/s. Graph construction was already small; the long-context collapse was eval time tied to cache capacity.

llama.cpp prompt throughput on this suite stayed far below the MLX engines. Its generation rate stayed near 3 tok/s. Each `llama-cli` process reloads the model, so wall time is not comparable to the in-process engines; the table uses the rates printed by llama.cpp.

On the four GSM8K items, LoopEngine and mlx-lm both answered the first question correctly and missed the other three under a 64-token cap and an "answer with the final number only" instruction. This suite is a latency probe, not a full GSM8K score.

Radix reuse stores loop-plane KV on token edges. On the shared-prefix scenario, the first request reused 0 tokens and the next three reused 17 tokens. Their median time to first token was 0.037 s, against 0.066 s without reuse. Decode speed stayed in the same range, because reuse only skips the shared prefill.
