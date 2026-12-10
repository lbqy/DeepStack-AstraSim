# DeepStack–ASTRA-sim 联合仿真

本项目研究 3D 堆叠 DRAM 加速器上稠密 Llama decode 的单步延迟。DeepStack 计算各算子在单个 die 内的执行时间，ASTRA-sim 调度带依赖的计算和通信事件，并模拟 die 之间二维 mesh 的链路争用。

开发基线为 DeepStack `17e21bf` 和 ASTRA-sim `4ce9ecf`。公开分支从 DeepStack 的源码快照开始，本地原始仓库保留完整参考模型。每次实验使用同一参考版本。工作区根目录是开发副本。

首版实验使用 TP8、2×4 mesh、KV 长度 2048、单步 decode 和串行计算通信依赖。8B/BS1 用于验证，70B/BS1 和 BS64 用于容量与性能评估。默认每向链路为 100 GB/s、10 ns/跳，这两个数值是实验参数。报告用各 rank 最大完成时间计算单步延迟，吞吐量为 batch size 除以该时间。

## 开发与验证

| 阶段 | 已验证的结果 |
| --- | --- |
| 环境 | WSL2 Ubuntu 22.04，CPython 3.11.15，CPU PyTorch 2.13.0，Python protobuf 4.25.8。原版 DeepStack 的 162 项测试全部通过。 |
| 原版独立基线 | 上游 8×H100、70B、BS64 的 decode 为 19.838 ms，降低 HBM 带宽后为 21.260 ms，降低 NoC 带宽并提高跳延迟后为 22.807 ms。 |
| 容量 | 从实际 GEMM 的分片维度计算 SWiGLU 下投影权重。参考 die 有 8 GiB。8B/BS1 需要 1.72 GiB/片，70B/BS1 和 BS64 分别需要 16.08 和 21.06 GiB/片。 |
| 事件 | 8B 每个 rank 有 32 层、448 个计算事件、160 次 AllReduce 和 32 次 ReduceScatter。无重叠重放与原有 `modeling_decode` 一致。 |

同组比较使用相同的输入张量与计算时间。DeepStack 基线为每个集合通信选择其估算最快的算法，ASTRA 端固定采用逻辑环，并在无环绕物理 mesh 上先行后列转发。比较两者时须同时考虑算法、端点开销、分块和链路排队。

ASTRA 中的微小集合通信采用显式字节对齐。例如 BS1 的 RMSNorm 在 DeepStack 请求 2 字节 AllReduce，TP8 的四个 ring chunk 共需至少 32 字节。输出分别记录原始输入、填充字节和实际跨链路字节。正计算时长向上取整到纳秒，`compute_rounding_ns_per_rank` 给出每个 rank 的累计误差。

复现命令见 [README.md](README.md)。原始环境、独立基线和依赖版本保存在本地 `results/baseline/`。

## 首轮实验结果

Llama3-8B/BS1 在默认配置上的联合时延为 **6.211616 ms**，吞吐为 **160.989 tokens/s**。其中设备内时间为 5.923488 ms，暴露通信时间为 0.288128 ms。跨所有物理跳合计传输 11,289,600 字节。独立重复运行得到相同的各项指标。

| 单独改变的参数 | DeepStack 解析时延 (ms) | 联合时延 (ms) | 暴露通信 (ms) |
| --- | ---: | ---: | ---: |
| 默认，100 GB/s、10 ns/跳、4 层连接 | 5.9411 | 6.2116 | 0.2881 |
| 50 GB/s | 5.9526 | 6.2257 | 0.3022 |
| 200 GB/s | 5.9354 | 6.2069 | 0.2834 |
| 5 ns/跳 | 5.9379 | 6.1254 | 0.2019 |
| 20 ns/跳 | 5.9475 | 6.3841 | 0.4606 |
| 2 层连接，容量相同 | 6.7772 | 7.0477 | 0.2881 |

在这一组 BS1 实验中，带宽从 100 提高到 200 GB/s 仅节省约 0.005 ms。跳延迟减半节省约 0.086 ms。连接的 DRAM 层数由 4 降到 2 时，单步增加约 0.836 ms，变化出现在设备内时间。70B 两种批大小的所有网络与连接层数组合均超出每片容量。[完整 CSV](docs/experiments/decode-mesh.csv) · [对比图](docs/experiments/decode-mesh.png)

验证包括 184 项 Python 测试、mesh 的 CTest 和真实 Chakra 轨迹测试。1000 字节以 50 GB/s 传过单跳、传播延迟 5 ns，实测耗时 25 ns。四个 rank 的 4096 字节 AllReduce 在独立微基准（端点延迟为 0）中耗时 360 ns。官方 16-rank AllGather 示例中各 rank 均在 323560 ns 完成。源码 wheel 在独立目录通过外部参考库运行了 8B 事件导出。

开发中修正了两个影响数值的问题。原容量估算对 SWiGLU 的下投影多除了一次 TP。固定版本的 ASTRA analytical 库按 GiB/s 解释带宽参数，mesh 接口现将十进制 GB/s 显式转换成后端所需单位。
