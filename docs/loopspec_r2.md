# Round 2 speculation measurements

Ouro-1.4B-4bit, batch size 1, greedy. Baseline is compiled decode. Round 1 is the previous depth-1 host pipeline. Round 2 depth 1 and depth 2 use scratch slots for side-branch KV instead of copying the main cache. Every speculative text matched the baseline.

| Scenario | baseline | Round 1 depth 1 | Round 2 depth 1 | Round 2 depth 2 |
| --- | ---: | ---: | ---: | ---: |
| short chat | 71.3 tok/s | 76.8 tok/s | 79.0 tok/s | 58.7 tok/s |
| GSM8K | 70.0 tok/s | 76.2 tok/s | 83.0 tok/s | 64.9 tok/s |
| shared prefix | 64.8 tok/s | 81.8 tok/s | 84.3 tok/s | 47.1 tok/s |
| long prefill | 73.0 tok/s | 96.0 tok/s | 96.5 tok/s | 92.4 tok/s |

Japan chat, short-chat index 1: baseline 69.4, Round 2 depth 1 89.7, Round 2 depth 2 67.8 tok/s. Rewrite chat, short-chat index 2: baseline 71.2, Round 2 depth 1 68.1, Round 2 depth 2 50.9 tok/s. Depth 2 acceptance on those two prompts is 1.00 and 0.90.

On the rewrite prompt, about 91% of depth-1 time and 94% of depth-2 time is spent in the host greedy readout, which waits for the recurrent step. The recurrent step itself is about 0.5 ms of graph build before that wait. Removing the full-cache copy did not move the bottleneck off the host sync.

A device-side `spec_step` and K-step driver are in `src/loopengine/spec_device.py` and `src/loopengine/spec_run.py`, but they are not on the generate path. Uncompiled Japan decode stalled and then emitted the wrong token, and compiled steps were not repeatable. A fully unrolled K=4 Ouro graph also hit a Metal command-buffer timeout. K=1/2/4/8 throughput is therefore not reported as a finished result.
