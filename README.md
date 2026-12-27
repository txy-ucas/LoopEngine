# LoopEngine

面向 Apple silicon 的 loop-transformer 推理引擎。权重按 loop 复用，KV cache 按 loop 管理，decode 阶段可以只保留最后一轮的 cache。

通用 Transformer 运行时通常把循环展开成更深的层，或者为每一轮单独留一份 cache。LoopEngine 把循环本身当作执行单位：同一组权重常驻统一内存，cache 策略按 prefill / decode 分开选。

## 为什么要单独做

Loop transformer（Ouro、Huginn 这类）用较少参数换更深的计算。代价是：

- 每一轮都要再跑一遍共享 block，decode 延迟随 loop 数上升
- 每一轮的 K/V 都不同，朴素 cache 随 loop 数线性变大
- Apple silicon 的 decode 受内存带宽限制，多出来的 cache 读写会直接变慢

引擎里的对应做法：

| 策略 | 行为 |
| --- | --- |
| `full` | 每一轮、每一层各留一份 KV，作为数值基线 |
| `decode_last` | prefill 写满各轮；decode 只读写最后一轮。cache 大约降到 1/loops，输出是近似而不是逐 token 相同 |
| `ring` | core 只保留固定数量的 slot，后续 loop 按模写入 |
| `kv_int8` | 按 token 做对称 int8，降低统一内存带宽 |

另外支持 Ouro 的 exit gate、Huginn 的 latent 变化提前退出，以及 prefill 分块，避免长提示一次占满内存。

重复请求可以用 radix tree 复用已经算过的前缀 KV。树的每条边保存该 token 段在各个 loop 平面上的 K/V。后一条请求只 prefill 没有命中的后缀。端侧基线见 `docs/edge_baseline.md`。

## 支持的结构

- **Ouro 风格**：整栈循环，sandwich RMSNorm，RoPE，SwiGLU，可选 early-exit gate。可加载 `ByteDance/Ouro-1.4B` 和 `mlx-community/Ouro-1.4B-4bit`。
- **Huginn 风格**：prelude → 循环 core（每轮重新注入输入）→ coda，交错 RoPE，QK bias。可加载 `tomg-group-umd/huginn-0125`（权重约 15 GB，需要足够的统一内存）。
- **内置 tiny 模型**：byte 级 Ouro 结构，用来在本机训练、测试和看 cache 策略差异。

计算走 MLX / Metal。4-bit 权重走 `quantized_matmul`，不必先反量化整模。

## 安装

需要 macOS 与 Apple silicon，Python 3.11+。

```bash
python3 -m pip install -e ".[dev]"
loopengine doctor
```

## 使用

训练内置模型：

```bash
loopengine train-tiny --steps 800
loopengine generate --model tiny --prompt "Loop transformers reuse" --loops 4 --cache full
loopengine generate --model ouro-1.4b-4bit --prompt "What is 3+5?" --reuse-prefix
```

拉取并运行 Ouro 4-bit：

```bash
loopengine pull ouro-1.4b-4bit
loopengine generate --model ouro-1.4b-4bit --prompt "The looped transformer" --chat --max-tokens 64
```

比较 cache 策略和 loop 深度：

```bash
loopengine bench --model tiny --max-tokens 24
```

本机服务，默认只监听 `127.0.0.1`：

```bash
loopengine serve --model tiny --port 8080
```

浏览器打开 `http://127.0.0.1:8080`。接口：

- `POST /v1/completions`
- `POST /v1/chat/completions`

请求体可以带 `loops`、`cache_policy`、`halt`、`halt_threshold`。

## 测试

```bash
python3 -m pytest -q
```

测试覆盖 cache 读写、int8 往返、带 cache 与不带 cache 的 logits 对齐、decode_last 的内存下降，以及 Huginn 小模型的 prefill/decode。

## 目录

```
src/loopengine/   引擎
data/             tiny 模型语料
models/tiny-loop  训练后的内置权重
models/hf/        pull 下来的检查点（不入库）
```

## Research & Notes

- `docs/research/`：各轮论文调研报告（`round1_papers.md`、`round2_papers.md`、`round4_papers.md`、`round5_papers.md`）。
- `docs/agent_notes/`：云端工程智能体留下的未提交工程笔记（decode 差距、超过 mlx-lm、GPU IO 与 KV、prefill 差距）。
