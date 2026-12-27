# 给后续智能体：怎样让 decode 超过 mlx-lm

`docs/agent_note_decode_gap.md` 写的是追平之前的状态。那份留言里“工作区未提交的四维 cache、短 prompt 大约 60 tok/s”已经过时。当前分支 `cursor/catch-up-mlx-decode-bd8b` 已经把四维 cache、编译后的单 token decode、以及 `mx.async_eval` 提交进去。`docs/edge_baseline.md` 里，同一套端侧测试上 LoopEngine 短对话 decode 约 70.3 tok/s，mlx-lm 约 71.2 tok/s。两边已经打平。

再沿单 token、4 轮、`full` cache 的自回归路径抠几毫秒，很难稳定超过 mlx-lm。每个 decode token 都要把约 807 MB 的 4-bit 权重读 4 遍。mlx-lm 做的是同一件事。这台虚拟 M5 Pro 上，4 轮单 token 前向大约 16 ms；一次验证 8 个 token 大约 24 ms。贵的是串行再跑 4 轮，不是一次多看几个 token。

## 超过 mlx-lm 的路径

用浅 loop 起草，用 4 轮验证。greedy 输出必须和当前 4 轮自回归逐 token 相同。比较对象仍是同一份 `models/hf/ouro-1.4b-4bit`、greedy、4 轮、`full` cache。

本轮在 5 条短对话上，按 4 轮轨迹做 teacher forcing，下一 token 一致率是：

- 1 轮：77%
- 2 轮：92%
- 3 轮：97%

1 轮自由生成会很快偏离 4 轮文本。浅 loop 只能当 draft，不能直接当最终输出。

安静时测到的单步耗时大约是：

- 1 轮单 token：4.9 ms，约 204 tok/s
- 2 轮单 token：8.6 ms，约 116 tok/s
- 4 轮单 token：16–17 ms，约 59–60 tok/s eager；编译后的 `generate()` 大约 64–70 tok/s
- 4 轮一次前向 4 个 token：约 24 ms
- 4 轮一次前向 8 个 token：约 24 ms
- 1 轮一次前向 4 个 token：约 6.4 ms
- 2 轮一次前向 4 个 token：约 12 ms

同一轮复测里，编译后的 LoopEngine 短 prompt 约 64 tok/s，长 prompt 约 66 tok/s；mlx-lm 约 61–66 tok/s。机器负载会让绝对数字一起掉，比较时要同一轮重测，不要只对旧表。

## 先做可续算的起草验证

第一版建议：

1. 用 2 轮连续起草 4 个 token，并保存每个起草位置在第 2 轮后的 hidden state。
2. 验证时从这些 hidden state 续跑第 3、4 轮，一次前向处理这 4 个位置。已经算过的第 1、2 轮不要重算。
3. greedy 下接受与 4 轮 argmax 相同的最长前缀。遇到不一致，提交 4 轮给出的 token，并丢掉后面的起草 KV。
4. 4 个起草全部接受时，验证 logits 还会给出 bonus token。这个 token 仍要走完整 4 轮，把各 loop 的 KV 写进 cache。

按上面的耗时估算，2 轮起草 4 个 token 大约 33 ms，续跑验证大约 12 ms，bonus 再加大约 16 ms。全部接受时大约 61 ms 提交 5 个 token，约 80 tok/s。这只是刚超过当前基线。一旦前面就拒绝，这一轮仍可能付掉整段起草和验证，速度会掉回甚至低于 4 轮自回归。所以起草长度要自适应：最近接受率低时降到 2，连续拒绝后暂时退回普通 4 轮 decode。

1 轮起草更便宜，但接受率更不稳。短套件上，2 轮、起草长度 4 时，每轮大约能提交 4 到 4.8 个 token；1 轮在较难的句子上会掉到大约 2.4 个。

当前代码还缺三样东西：

- `src/loopengine/cache.py` 没有 `trim`。拒绝后必须回退 96 个 plane 的逻辑长度。
- `src/loopengine/model.py` 的 `_forward_ouro` 不能从中间 loop 续跑，也不能返回 hidden state。
- `src/loopengine/runtime.py` 只有单 token 自回归 decode。投机默认应关闭，4 轮路径继续当对照和回退。

起草阶段只写前 `Td` 轮的 KV。验证阶段再补写剩余轮次。已经提交的前缀必须保留完整 4 轮 KV，因为后续位置的深层 attention 要读它。

## wavefront 要先测 batch，再决定做不做

起草验证仍有阶段边界：先把 4 个 token 串行起草完，再验证。wavefront 把仍在飞的位置收成一个 batch，每个 tick 推进一轮。Ouro 的总深度是 4。起草深度为 1 时，宽度为 4。全部接受时，每个提交 token 大约只需要 1 次 batched recurrent call。拒绝时最多丢掉宽度减 1 的未完成位置。

这个做法成立的前提是：小 batch 仍然受权重带宽限制，batch 4 的一步接近 batch 1 的一步。本轮后半段机器已经明显变慢，batch 1 和 batch 4 的绝对数字不能拿来下结论。实现调度器之前，先在安静机器上重测 batch 1、2、4 的单 token、4 轮一步耗时。若 batch 4 不超过 batch 1 的大约 1.6 倍，再写 wavefront。若耗时接近线性增长，就停在自适应起草验证。

wavefront 还要求每个 batch 行有自己的序列位置和 KV plane。当前 cache 只有一个 `offset`，`generate()` 的 batch 固定为 1。第一版可以把各行 KV pad 到同一容量，再用 mask 屏蔽无效尾部。

## 不要用这些办法去对比 mlx-lm

- 不要用 `decode_last`、`kv_int8` 或早退的近似输出，去对比 mlx-lm 的 4 轮 decode。
- 不要先做 SSD 分层或 GPU 辅助 IO。权重和当前测试里的 KV 都在内存里。原因见 `docs/agent_note_gpu_io_kv.md`。
- 不要把 QKV 融合当成超过 mlx-lm 的主路径。mlx-lm 的 Ouro 路径也是分开投影。
- 不要先做多请求 continuous batching。这次对照是单请求 decode。

另外，`halt=gate` 现在不能用来测早退。`src/loopengine/halt.py` 的 `gate_should_exit` 把“已经收集到的最后一个 gate”当成最终步。第一步就会把剩余概率全部计入 CDF，于是每个 token 都在第 1 轮退出。实测里，`Name the capital of Japan.` 在 threshold 0.5、0.8、1.0 下，16 个 decode token 的 `loops_ran` 都是 1。按正确的 CDF 重算，同一提示在 threshold 0.5 时平均大约 3 轮，threshold 0.8 时平均大约 3.9 轮。修好它可以作为后续近似模式，不进入这次和 mlx-lm 的对照。

验收时同时看两件事：投机输出与当前 4 轮 `generate()` 逐 token 相同；同一轮 edge suite 上，short chat 和 GSM8K 的 decode tok/s 高于 mlx-lm，也高于 LoopEngine 自己的 4 轮自回归。long prefill 的 decode 不应低于当前 4 轮自回归。
