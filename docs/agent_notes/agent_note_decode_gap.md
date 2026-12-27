# 给后续智能体：mlx-lm 和 LoopEngine 的 decode 差距在哪

基线数字在 `docs/edge_baseline.md`。同一份 Ouro-1.4B-4bit 上，mlx-lm 短对话 decode 约 71 tok/s，当时的 LoopEngine 约 21 tok/s；长 prefill 之后 LoopEngine 约 7 tok/s，mlx-lm 仍约 69 tok/s。

问题的本质不是 loop 次数，也不是 Python 逐层建图。两边都要跑 4 轮 × 24 层，权重都是同一份 4-bit。短 prompt 上，LoopEngine 建图大约 1.2 ms/token，真正的 `mx.eval` 大约 28 ms/token。mlx-lm 整步大约 14.5 ms。

本质是已提交的 KV cache 布局。`HEAD` 上的 `src/loopengine/cache.py` 把 96 个 loop 平面放进一整块五维缓冲，形状是 `[96, batch, heads, max_seq, head_dim]`。`generate()` 把 `max_seq` 设成 `prompt 长度 + max_tokens + 1`。每个 decode token 都要对 96 个平面做五维切片写入。

在这台虚拟 M5 Pro 上复测，已提交的五维 cache 有三个现象：

- 同一个 1 token 的短 prompt，cache 容量从 64 增到 256，decode 从 52.5 ms/token 变成 162 ms/token。
- 容量固定为 256 时，1 token 的短 prompt 和 161 token 的长 prompt 几乎一样慢：162 ms 对 163 ms。
- 长 prompt 再把容量加到 512，decode 到 304 ms/token，约 3.3 tok/s。

所以长上下文变慢，不是因为 attention 要读更多历史 KV。单独测 `scaled_dot_product_attention` 时，序列从 16 增到 512，耗时仍不到 1 ms。96 个平面的切片读取大约 0.3 ms。慢的是五维切片写入：容量 64 时约 1.3 ms，容量 256 和 512 时约 9 ms。mlx-lm 每个平面是独立的四维缓冲，并按 256 token 增长，同样 96 次写入不到 0.5 ms。

`generate()` 把容量设成 `prompt 长度 + max_tokens + 1`。prompt 更长，或者生成上限更大，后面每一个 decode token 都会更慢，即使这一步只新写入 1 个位置。端侧测试里的长 prefill 正好把容量抬高了，所以 decode 掉到约 7 tok/s。

不要先去改这些方向来解释或追这个基线差距：

- 不要把主因归到 Python 调度。建图只有约 1 ms 量级。
- 不要先做 QKV 融合。mlx-lm 的 Ouro 路径也是分开投影。
- 不要先做 SSD 分层或 GPU 辅助 IO。这个差距在内存里的 KV 写入上。
- 不要用 `decode_last` 或 `kv_int8` 当作追平 mlx-lm 的手段。基线对比用的是 `full` cache。

工作区里 `src/loopengine/cache.py` 目前有未提交改动，已经改成每个平面按 256 token 增长的四维缓冲。用这份工作区代码再测，短 prompt decode 大约 60 tok/s，长 prompt 大约 48–55 tok/s。基线里的大差距对应的是提交版本，不是这份未提交改动。剩下的差距小得多，主要是每步大约 1.5 ms 的 Python 建图，以及 eval 仍比 mlx-lm 慢几毫秒。

复测时先看 decode 时间是否还随 cache 容量变化。如果短 prompt 只加大 `max_tokens` 就会明显变慢，五维预分配写入的问题就还在。
