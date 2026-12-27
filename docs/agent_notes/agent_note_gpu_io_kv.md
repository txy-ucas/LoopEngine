# 给后续智能体：GPU-assisted IO 不要拿来在 decode 里搬 KV

产品代码里的 KV 全部在统一内存中，由 MLX 数组持有。仓库没有 MTLIO、SSD spill 或分层 KV。

- `src/loopengine/cache.py`：每个 loop 平面一块四维缓冲，按 256 token 增长。`attend()` 写入当前 token，再把前缀交给 attention。
- `src/loopengine/runtime.py`：prefill 写满 cache，decode 每步读写这份常驻 cache。
- `src/loopengine/radix.py`：前缀复用把各平面 KV 存在内存树里，预算 512 MiB。

GPU-assisted IO 只存在于先前的原型，不在本仓库：

- `/tmp/swarm-metal-io/native/metal_io/`：`MTLIOCommandQueue` + `loadBuffer` 把文件读进 shared `MTLBuffer`，GPU 可直接读，并用 `MTLSharedEvent` 同步。
- `/tmp/swarm-tier-store/`：64 KiB 对齐的 RAM+SSD 分层存储，`layer_major` 让同一层的 KV 页连续。
- `/tmp/swarm-io-overlap/`：后台 `pread` 能和 Metal 计算重叠；这台虚拟机上 MTLIO 冷读明显更慢。

## 先把“搬运”说清楚

Apple silicon 是统一内存。GPU 算出的 K/V 已经在同一块 DRAM 里，没有独立显存，也就没有“把 KV 从 CPU 搬到 GPU”这一步。

MTLIO 做的是从文件把数据装进 Metal 可见缓冲。`MTLIOCommandBuffer` 只有 load（`loadBuffer` / `loadBytes` / `loadTexture`），没有把 GPU buffer 写回磁盘的 store。所以“GPU-assisted IO 搬运 KV”实际只能覆盖 SSD 到统一内存的回载。写回仍要走 `pwrite`、`mmap` 或页缓存。

## 为什么不能用它扛 decode

Ouro-1.4B、`full` cache、bf16：96 个平面，每 token 约 768 KiB KV。上下文 2048 约 1.50 GiB，8192 约 6.00 GiB。

Decode 每生成一个 token，attention 都要读完整历史前缀。70 tok/s 时，2048 上下文大约每秒要从 KV 读 100 GiB 量级，这是统一内存带宽问题。若每步都从 SSD 重读 1.5 GiB，即使用这台机器上约 8–16 GB/s 的冷顺序读，也会掉到个位数 tok/s。因果 attention 对 KV 是扫描式访问，LRU 几乎留不住下一 token 还要用的页。先前的加载顺序模拟也得到同一结论：KV 一旦大于 RAM，每个 decode token 都要重读几乎整份 cache。

live decode KV 必须留在统一内存。分层和 GPU IO 解决的是容量和冷启动，解决不了 decode 带宽。

## 已有测量

这台环境是虚拟化 Apple M5 Pro、10 GiB 统一内存、VirtIO 盘。数字不能直接当成裸金属 Mac 内置 SSD 的最终值，但方向已经清楚。

- MTLIO `loadBuffer` 可用，shared buffer 可被 GPU 直接读，不必再 blit。
- 页缓存命中时，MTLIO 并不比 CPU 装载更快。16 MiB warm：MTLIO 大约 12–17 GB/s，CPU `loadBytes` 大约 19–20 GB/s。
- `purge` 之后，MTLIO 与计算重叠的墙钟约 689 ms，后台 `pread` 重叠约 101 ms。这台机器上更快的重叠方式是后台 `pread`。
- 冷 64 KiB 读：`pread F_NOCACHE` 约 1.18 GB/s；大块冷顺序读可以到 8–16 GB/s。KV 若按 64 KiB 随机页回载，会先被随机读延迟卡住。`layer_major` 连续布局是为了把回载收成大块顺序读。
- 当前端侧套件的上下文很短，权重 807 MB 加 KV 都能留在 10 GiB 里。这时最快的策略是全部常驻。

## 这条方案真正能用的位置

GPU-assisted IO 只适合一次性、可重叠、回载后会反复使用的数据：

1. 进程启动时装权重。权重大块、只读、会复用。Ouro 4-bit 已经放得下，收益主要是启动时间。
2. 前缀 KV 从 SSD 回到内存，发生在请求开始前。回载一次后，后续 decode 仍走统一内存。
3. 会话挂起后恢复。同样是请求边界上的一次搬运。

不要用它做这些事：

- 每个 decode token 换入换出 live KV
- 把 radix 树的热前缀放到 SSD 再按 token 取回
- 指望 MTLIO 完成 KV 落盘

即便做冷前缀回载，也要先过 MLX 这一关。当前 cache 和 radix 持有的是 `mx.array`。MTLIO 写入的是 `MTLBuffer`。若中间再拷一次，MTLIO 省下的 CPU 参与就被拷贝吃掉。更干净的落地是：页对齐文件 `mmap` 后直接给 GPU 看，或 `pread` 进已经按平面排好的缓冲。MTLIO 只有在真机上稳定快过 `pread`，并且能无拷贝交给 MLX 时，才值得作为回载后端。

## 若以后要做分层 KV

先减驻留，再考虑磁盘。

1. 继续让 live decode KV 常驻统一内存。
2. 长上下文先用已经存在的 `decode_last`、`kv_int8` 降容量。`full` 在 8k 已到 6 GiB，这台 10 GiB 机器会先碰到容量，而不是 IO API。
3. radix 前缀超过 512 MiB 时，把冷前缀按 `layer_major`、64 KiB 对齐写到 SSD；命中后再一次性装回各平面。
4. 回载默认用后台 `pread` 或 `mmap`，并与当前请求的计算重叠。MTLIO 作为可切换后端，用同一套正确性和带宽探针在真机上复测。
5. 验收看请求边界的 TTFT 和回载字节数。不要用 decode tok/s 证明 GPU IO 成功，因为成功的 decode 路径不应每步碰 SSD。

当前方案若理解成“用 MTLIO 在 decode 中搬运 KV”，方向不对：统一内存里没有 CPU-GPU 搬运，MTLIO 也不能写回，decode 又必须反复读完整前缀。能成立的版本是：live KV 留在统一内存；只有冷前缀或挂起会话在请求开始前从 SSD 装回。就这台机器已有的测量，回载默认走后台 `pread`/`mmap` 更稳。MTLIO 保留为真机复测后的可选装载路径。
