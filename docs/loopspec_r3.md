# Round 3 device-side depth-1 speculation

Ouro-1.4B-4bit, batch size 1, greedy. Baseline is compiled decode. Host depth 1 is the Round 2 host pipeline. Device depth 1 runs a compiled single `spec_step`, then the host submits K steps and reads the previous ring buffer while the next chunk is in flight. Every row matched the baseline token for token. Japan `[504, 3575, 282, 3085]` continues with `314`, and three compiled runs produced the same tokens.

| Scenario | baseline | host depth 1 | device K=1 | device K=2 | device K=4 | device K=8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short chat | 68.9 | 74.6 | 30.8 | 32.1 | 30.8 | 23.3 |
| GSM8K | 67.2 | 87.4 | 27.1 | 26.6 | 25.0 | 21.6 |
| shared prefix | 60.2 | 75.6 | 32.2 | 28.7 | 22.3 | 10.8 |
| long prefill | 69.2 | 100.4 | 34.4 | 35.4 | 30.0 | 23.9 |

Japan chat: baseline 68.5, host depth 1 83.7, device K=1 33.9, K=2 36.0, K=4 32.9, K=8 20.9 tok/s. Rewrite chat: baseline 69.9, host depth 1 67.8, device K=1 27.7, K=2 29.1, K=4 27.7, K=8 21.1 tok/s.

On the rewrite prompt, host depth-1 decode spent 92.7% of decode time inside the greedy `mx.eval` readout. The device path spent 0.20% (K=1), 0.12% (K=2), 0.04% (K=4), and 0.02% (K=8) waiting for the ring-buffer readback. Graph construction stayed near 0.5–1.2 ms per step. The host sync is no longer the limiter.

The new limiter is compiled step latency. One rewrite device step takes 12.8 ms and advances up to four depth-1 branches. A compiled batch-4 branch loop on the host path takes about 6.3 ms, and one baseline token takes about 14.5 ms for all four loops. The device step also pays for dynamic loop-plane KV updates. Rewrite acceptance is 0.60, so 25 recurrent steps produce 10 verified tokens. Larger K lowers throughput because a finished request still executes the rest of the in-flight chunk, and each of those steps still runs the full layer stack.

`pytest -q tests/test_engine.py` passed 12 tests, including the Japan regression and three repeated device runs.
