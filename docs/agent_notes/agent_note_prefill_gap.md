# 给后续智能体：LoopEngine 的 prefill 和 mlx-lm 差在哪

测量环境：这台虚拟 Apple M5 Pro，10 GiB 统一内存，Ouro-1.4B-4bit，4 轮，`full` cache，batch size 1。长 prefill 提示词是 `data/edge_suite.json` 里那条，两边 tokenizer 都切成 **197** token，最后位置 logits 的 max abs diff 为 0，argmax 同为 330。

## 先看现在的差距

`docs/edge_baseline.md` 里更早的数字是：长 prefill TTFT，mlx-lm 0.389 s，LoopEngine 0.550 s。那组 LoopEngine 数字来自五维 KV cache 的版本。

当前已提交代码（四维、按 256 token 增长的平面）在同一条 197 token 提示词上复测：

| 路径 | 中位耗时 |
| --- | ---: |
| LoopEngine `generate()` 的 prefill | 0.354 s |
| LoopEngine 只跑一次 197 token forward 并 `mx.eval(logits)` | 0.354 s |
| mlx-lm 一次 forward 整段 prompt 并 eval logits | 0.351 s |
| mlx-lm `generate_step` 风格：先跑 196 token 并只 eval cache，再跑最后 1 token | 0.378 s |
| mlx-lm `stream_generate` 的套件 TTFT | 0.394 s |

同一套端侧提示词上，当前 LoopEngine 的 TTFT 已经不低于 mlx-lm。短对话大约 0.067–0.114 s，mlx-lm 大约 0.121–0.151 s。GSM8K 大约 0.121–0.173 s，mlx-lm 大约 0.163–0.213 s。共享前缀大约 0.066 s，mlx-lm 大约 0.112 s。

套件 TTFT 的计时口径不同。LoopEngine 的 `prefill_s` 只包 `_prefill`，不含 tokenize。mlx-lm 的 TTFT 从 `stream_generate` 开始算到第一个 token，含 tokenize 和采样。这条长提示词 tokenize 大约 0.35 ms，解释不了上面的差别。mlx-lm 为了省一次无用的前缀 logits，会把 prompt 拆成 `N-1` 再加最后 1 个 token，所以它的 generate 风格 prefill 会比“整段一次 forward”略慢。

把 `max_seq` 从 197 加到 512，当前 LoopEngine 的 197 token prefill 仍是 0.352–0.355 s。prefill 时间已经不跟 cache 容量走。

## 旧基线那 0.16 s 从哪来

提交 `447b297` 的 `LoopKVCache` 把 96 个平面放进一整块五维缓冲：

```python
self.keys = mx.zeros((n_planes, batch, n_kv_heads, max_seq, head_dim), dtype=dtype)
self.values = mx.zeros((n_planes, batch, n_kv_heads, max_seq, head_dim), dtype=dtype)
```

写入和读出都是五维切片：

```python
self.keys[plane, :, :, offset:end, :] = k.astype(self.dtype)
return self.keys[plane, :, :, :end, :], self.values[plane, :, :, :end, :]
```

`generate()` 把 `max_seq` 设成 `prompt 长度 + max_tokens + 1`。长 prefill 的 `max_tokens` 是 16，所以 197 token 的请求会按容量 214 来分配。

用 `447b297` 的源码复测同一条 197 token 提示词：

| 容量 `max_seq` | 旧引擎 isolated prefill | 当前引擎 |
| ---: | ---: | ---: |
| 197 | 0.462 s | 0.352 s |
| 214 | 0.472 s | 0.354 s |
| 256 | 0.493 s | 0.353 s |
| 512 | 0.637 s | 0.355 s |

旧引擎长 prefill 的 `generate()` TTFT 中位 0.475 s，第一次样本 0.604 s。基线表里的 0.550 s 落在这个范围。旧引擎这段时间几乎全在 `mx.eval`：容量 214 时建图 1.4 ms，eval 468 ms。

把 96 次 cache 写入和 SDPA 串成一条链，只保留最后的 hidden，旧五维 cache 的耗时是：

| 容量 | 五维链 | 当前四维链 |
| ---: | ---: | ---: |
| 197 | 115 ms | 6.4 ms |
| 214 | 124 ms | 7.6 ms |
| 256 | 148 ms | 7.6 ms |
| 512 | 300 ms | 7.6 ms |

容量 214 时，五维链比四维链多大约 116 ms。旧引擎整模 prefill 0.472 s，当前整模 0.354 s，差大约 118 ms。两条测量对得上。多出来的时间在五维切片写入，以及随后 attention 读这些切片；它随分配容量增长，不随这次真正写入的 token 数单独决定。

零填充本身不是主因。五维 `mx.zeros` 在容量 214 时大约 1.7 ms。单独把已经算好的 197 token K/V 写进 96 个平面，五维大约 28 ms，当前四维大约 4 ms。真正贵的是 prefill 图里 96 次“写入后再切片读出”串在一起。

单独测 96 次 SDPA 时，五维切片和连续四维都大约 4.5 ms。attention 核本身没有在这条路径上拉开差距。

## 当前路径上还剩什么

这些项目解释不了旧基线的 0.16 s，当前也只占几个到几十毫秒：

- Python 建图：长 prefill 大约 1.5–2.5 ms。mlx-lm 同样大约 2.6–3.1 ms。
- `lm_head`：197 个位置一起投影大约 9 ms。只 eval cache、不 eval logits 时，LoopEngine 从 354 ms 降到 344 ms。mlx-lm 在 `N-1` 那段也是只 eval cache，所以 generate 路径会省掉前缀上的 lm_head；最后 1 个 token 仍要算。
- `halt="off"` 时仍然计算 early-exit gate，测不出稳定差距。
- `Linear` 里的 dtype cast、每层自己选 `"causal"` mask、exit gate，都不是主因。
- 默认 `prefill_chunk=256`。197 token 的套件长提示词一次就能跑完。512 token 时，chunk 256 大约 832 ms，一次跑完大约 800 ms，大约多 32 ms。mlx-lm 默认 `prefill_step_size` 是 2048。
- 进程里第一次请求仍可能偏慢。短对话第一条的第一次样本到过 0.248 s，随后稳定在 0.114 s。套件在计时前会先跑一次 `"Hello"`。

## 不要用这些方向解释这条差距

- 不要先归到 loop 次数或 Python 逐层调度。两边都是 4 × 24，建图只有 2 ms 量级。
- 不要先做 QKV 融合。mlx-lm 的 Ouro 路径也是分开投影；当前整模 prefill 已经和 mlx-lm 一次 forward 对齐。
- 不要先做 SSD 分层或 GPU 辅助 IO。旧差距发生在统一内存里的五维 KV 切片上。
- 不要用 `decode_last` 或 `kv_int8` 来追这条基线。对比用的是 `full` cache。

复测时先固定同一串 token id，再分开报三件事：LoopEngine `_prefill`、mlx-lm 整段 forward、mlx-lm `stream_generate` TTFT。若长 prefill 又随 `max_tokens` 或 `max_seq` 变慢，先查 cache 是否又回到了按容量分配的整块缓冲。
