# DeepStack–ASTRA-sim

This fork models dense Llama decode on an array of 3D DRAM-stacked dies.
DeepStack supplies the duration of local computation including DRAM service.
ASTRA-sim executes the per-rank Chakra DAG and models contention on a row-first,
two-dimensional mesh with independent directed links. Decode supports serial
execution and wave-level overlap of local computation with ring collectives.

[配置模型与网格](#配置模型与网格) · [运行重叠对照、导出 Perfetto 和热点图](#computecommunication-overlap-and-profiling) · [接入新的解码模型](#接入新的解码模型)

On x86-64 Linux (including WSL2 Ubuntu 22.04), install Git, a C++17 compiler,
CMake 3.22+, Python 3 with pip, `protobuf-compiler` and `libprotobuf-dev`.
Point `DEEPSTACK_REFERENCE_ROOT` at a complete local checkout of the original
[DeepStack artifact](https://github.com/tile-ai/DeepStack/tree/17e21bf54115e11b9e7c6edc0b2d1723d25d022b).
The source distribution uses the separately installed, licensed reference models.

```bash
export DEEPSTACK_REFERENCE_ROOT=/absolute/path/to/DeepStack
bash scripts/setup_cosim_env.sh
bash integrations/astra/build.sh
source ~/.cache/deepstack-astrasim/venv/bin/activate
python -m mosaic.cosim run --config examples/cosim/llama8b.json --output results/8b
python examples/cosim/experiment.py --output results/first-study
python -m pytest
```

Use a fresh output directory for each invocation. The single-case command writes
the model configuration, capacity decision, and CSV/JSON summary. Feasible runs
also contain the DeepStack stages, per-rank ET files and readable dependencies,
ASTRA inputs, logs and per-rank finish times. The study produces a comparison
table and latency plot. The `bandwidth_gbyteps` configuration field is measured in
decimal **gigabytes per second**. The default 100 GB/s and 10 ns per hop are
experimental assumptions. Native ring operations use four equal chunks.
The exporter records both logical per-rank input bytes and the aligned input
size that permits whole-byte ring slices. Network time includes endpoint
overhead, chunk forwarding and queueing. The original DeepStack baseline uses
its own analytical collective selection.

See [Project.md](Project.md) for validated configurations and experimental results.

## 配置模型与网格

从本仓库根目录运行 `python -m mosaic.cosim run`。每次仿真模拟一个 decode 步骤，每个序列在已有 KV 缓存上生成一个 token。DeepStack 估算算子在单个 die 上的执行时间（含本地 DRAM 访问），Python 将计算与通信依赖写成每个 rank 的 Chakra 轨迹。随后 Python 启动 `deepstack_astra_mesh` 子进程，由其中链接的 ASTRA-sim 核心和拥塞感知网络后端调度事件、模拟逐跳排队并给出完成时间。自定义构建位置可以用 `--binary PATH` 或环境变量 `ASTRA_MESH_BIN` 指定。[运行入口](src/deepstack/mosaic/cosim/run.py) · [ASTRA 构建与接口](integrations/astra/README.md)

| JSON 配置项 | 默认值 | 含义 |
| --- | --- | --- |
| `model` | `"llama3_8b"` | 联合仿真入口接受 `llama3_8b`、`llama3_70b`。 |
| `batch_size`、`kv_length` | `1`、`2048` | 同时解码的序列数、每条序列已缓存的 token 数。均为正整数，内置 Llama 配置的 KV 长度上限为 131072。 |
| `rows`、`cols` | `2`、`4` | 二维 mesh 的行列数，每个 die 对应一个 rank。所有 rank 组成一个 TP 组，TP 等于行列乘积，支持 1、2、4、8。 |
| `bandwidth_gbyteps`、`latency_ns` | `100`、`10` | 每条有向链路的十进制 GB/s 和每跳传播延迟（ns）。正反方向独立占用链路。 |
| `dram` | `"default"` | `half`、`full` 改变已连接的 DRAM 层数，各配置的参考容量均为 8 GiB/die。 |
| `overlap` | `"none"` | `none` 串行，`waves` 对可分波的算子启用计算通信重叠。命令行 `--overlap` 优先于 JSON。 |

可选用以下三个配置文件。每次运行请指定空目录或新目录。下面的命令使用 70B 检查每片容量是否足够。[8B 串行](examples/cosim/llama8b.json) · [8B 分波](examples/cosim/llama8b_overlap.json) · [70B](examples/cosim/llama70b.json)

```bash
python -m mosaic.cosim run --config examples/cosim/llama70b.json --output results/70b-check
```

先看 `summary.json` 的 `status`、`footprint_bytes` 和 `capacity_bytes`。上述 70B/BS1/TP8 配置每片需要约 16.08 GiB，结果为 `OOM`，流程在启动 ASTRA 前结束，时延字段为 `null`。可用 8B/BS8 的下列命令跑通完整分析流程。

## Compute/communication overlap and profiling

Run the same TP8, batch-8 workload twice to compare schedules. Both profiling
switches also work independently and with the serial schedule.

```bash
python -m mosaic.cosim run --config examples/cosim/llama8b_overlap.json \
  --overlap none --output results/bs8-serial
python -m mosaic.cosim run --config examples/cosim/llama8b_overlap.json \
  --overlap waves --perfetto --hotspots --hotspot-window-ns 1000 --output results/bs8-waves
```

`overlap` defaults to `none`. With `waves`, an eligible SWiGLU down-projection
launches a ReduceScatter as soon as a group of complete output tiles supplies
data to every TP rank. The next compute wave can run concurrently. The residual
consumer waits for all waves. The model uses DeepStack's tile geometry, equal
compute time per wave and zero additional cost for packing output by rank.
RMSNorm can likewise issue an AllReduce for a group of tokens once their
local hidden-dimension reductions are complete. Each reduced scalar belongs
to exactly one wave.
Local compute durations include DeepStack's DRAM estimate and stay fixed during
overlap. Concurrent communication contends for mesh links. Shared SM/DRAM
interference between compute and the communication engine is outside this model.
Other stages retain their existing dependencies. `schedule.json` records the
tile geometry, eligibility and applied wave count. The batch-1 example has no
eligible stages.

| Output | What to inspect |
| --- | --- |
| `stages.json`, `events.jsonl`, `schedule.json` | Inspect producer/consumer dependencies, the emitted nodes and aligned bytes for each rank, and which stages actually used multiple waves. |
| `summary.json`, `astra.json` | The summary uses the last-finishing rank (lowest rank on a tie). `communication_busy_ns` is the union of its communication intervals, `overlap_ns` is the intersection with compute, and `exposed_communication_ns` is the remainder. `communication_ns` is an alias for exposed communication. Compute + exposed communication + idle equals the rank finish time. `astra.json` includes every rank. |
| `perfetto.json.gz` | Open the compressed file in [Perfetto UI](https://ui.perfetto.dev). Expand a die and search for `down_projection/wave` to see compute and communication on separate tracks. The mesh process shows each physical transmission, with queue wait, bytes and arrival time in its arguments. |
| `link_hotspots.png`, `.csv`, `.json` | Each arrow is a directed physical link. Color is its whole-run average bandwidth utilization divided by the maximum across this run. Arrow labels show the absolute percentage of rated bandwidth. The plot also reports peak bandwidth and fixed-window utilization. |
| `activity.json` | The shared source for both exports, with raw simulated timestamps in ns for every node and physical hop. Sub-nanosecond transmissions retain their bytes and appear as instants in Perfetto. |

`deepstack_ms` reports DeepStack's analytical estimate for the requested mode.
`deepstack_serial_ms` always reports its serial estimate. The ASTRA comparison
uses `latency_ms`, which includes queueing, per-wave collective startup and
dependencies.

比较两个配置时，先看 `latency_ms` 的变化，再用 `overlap_ns` 和 `exposed_communication_ns` 解释差异。8B/BS8 示例隐藏了 41.600 µs 通信，扣除分波新增的启动开销后，单步从 4.503200 ms 降至 4.484832 ms。随着消息进一步变小，新增启动与对齐开销也可能使总时延上升。[串行与分波对照实验](Project.md#计算通信重叠与链路热点)

热点图色条的 1.0 表示**本次运行中全程平均利用率最高的链路**。比较不同模型时，使用绝对值，并保持相同的 `--hotspot-window-ns`。`summary.json` 中的 `max_bandwidth_utilization` 是最忙链路的全程平均利用率，`max_window_peak_bandwidth_utilization` 是所有链路和窗口中的带宽利用率峰值。两者均以额定带宽为分母，0.01 表示 1%。例如 BS8 的最深色对应平均 1.433%，1,000 ns 窗口的峰值为 32.768%（32.768 GB/s）。[示例热点图](docs/experiments/llama8b-bs8-link-hotspots.png) · [逐链路数据](docs/experiments/llama8b-bs8-link-hotspots.csv)

## 接入新的解码模型

`mosaic.llm_arch` 中的模型描述可供 DeepStack 解析建模使用。若目录里还没有目标模型，可参考 `LLM_Arch` 描述其层数、注意力、FFN 结构和张量数据类型。要通过 ASTRA 获得时间线和链路热点，还需将模型接入 `mosaic.cosim` 的事件生成器。以下以仓库已有的 **Qwen2.5-7B** 为例。其 28 层使用 GQA 和稠密 SWiGLU，28 个查询头共享 4 个 KV 头，可复用现有层模板。[模型描述基类](src/deepstack/mosaic/llm_arch/llm_base.py) · [Qwen2.5-7B 定义](src/deepstack/mosaic/llm_arch/qwen2_5_7b.py) · [DeepStack 解析入口示例](examples/custom_accelerator.py)

1. 在 `decode.py` 的 `configuration()` 中加入模型名 `qwen2_5_7b`，按该模型描述校验 `kv_length <= 32768`。在 `build_decode()` 中从 `mosaic.llm_arch` 导入 `Qwen2_5_7b`，为现有构造函数映射加入 `"qwen2_5_7b": Qwen2_5_7b`。函数将从实例读取层数、隐藏维度、注意力头数、FFN 宽度与数据类型。[配置校验与事件生成器](src/deepstack/mosaic/cosim/decode.py)
2. 核对层结构与张量分片。现有模板每层依次执行 RMSNorm、GQA、残差加、RMSNorm、SWiGLU、残差加。这个例子选 2×2 mesh，让 4 个 KV 头恰好分到 4 个 rank。完成上述接入后，将以下配置保存为 `qwen7b.json`，先跑串行基线。

   ```json
   {"model": "qwen2_5_7b", "rows": 2, "cols": 2, "batch_size": 1, "kv_length": 2048}
   ```

   ```bash
   python -m mosaic.cosim run --config qwen7b.json --overlap none --output results/qwen7b-serial
   python -m mosaic.cosim run --config qwen7b.json --overlap waves --perfetto --hotspots --output results/qwen7b-waves
   ```

3. 用同一模型、芯片、TP、batch 和 KV 长度运行 DeepStack 的 `modeling_decode`，关闭重叠，核对 `deepstack_serial_ms`。随后检查 `stages.json` 中的层数与集合通信逻辑字节，再比较两次 ASTRA 的 `latency_ms`。若 `schedule.json` 的 `applied_stages` 为 0，表示该配置没有满足分波条件的算子。[串行基线与分波验证示例](tests/test_cosim_decode.py)

按上述步骤在临时副本中验证，Qwen2.5-7B 的 28 层解码块得到 **7.811267 ms** 的 DeepStack 串行估计和 **7.909328 ms** 的 ASTRA 时延。此 BS1 配置的 `applied_stages` 为 0，两次 ASTRA 时延相同，分波命令仍会导出 Perfetto 和热点图。该时延覆盖层模板中的算子，词嵌入、输出词表投影、采样及独立的 Q/K/V 偏置操作均在本例计时范围之外。

**DeepSeek-V3 等异构层模型**还需扩展层模板。仓库的 DeepSeek-V3 描述包含 MLA、3 层稠密 FFN 和 58 层 MoE。接入时要按实际层型生成计算与依赖，根据所选并行策略和路由生成专家分发、回收流量，并核对每片权重、KV 缓存和激活占用。现有导出器支持全 TP 组的 AllReduce、ReduceScatter、AllGather 和显式点对点 `exchange`。若专家路由使各 rank 的计算量不同，还需扩展当前对称的 rank 计算模板及其时间校验。分波只应释放生产者已计算完成的数据。[DeepSeek-V3 模型描述](src/deepstack/mosaic/llm_arch/deepseek_v3.py) · [事件与字节约定](src/deepstack/mosaic/cosim/trace.py) · [逐 rank 计时校验](src/deepstack/mosaic/cosim/run.py)

## Upstream DeepStack documentation

<p align="center">
  <img src="docs/badges/acm-artifacts-available-v1.1.jpg" height="110" alt="ACM Artifacts Available">
  <img src="docs/badges/acm-artifacts-evaluated-functional-v1.1.jpg" height="110" alt="ACM Artifacts Evaluated — Functional">
  <img src="docs/badges/acm-results-reproduced-v1.1.jpg" height="110" alt="ACM Results Reproduced">
</p>

Analytical modeling for GPU and 3D-stacked LLM inference.

Paper: [DeepStack: Facilitating Co-Design Exploration of 3D DRAM-Stacked Accelerators for Distributed LLM Inference](https://arxiv.org/abs/2604.04750).

`main` provides the latest version of DeepStack, with ongoing bug fixes and
model updates, such as improved energy modeling for computations on zero-padded
inputs. We recommend `main` for using and extending DeepStack. These updates
may produce results that differ from those reported in the paper.

The [`ae`](https://github.com/tile-ai/DeepStack/tree/ae) branch preserves the
model snapshot and evaluation workflow from the paper submission. Use it to
reproduce the paper's results. The badges above refer to this evaluated artifact.

## Install

Use CPython 3.11 on x86-64 Linux. Modeling runs on CPU; no GPU or model weights
are needed.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

## Custom accelerator configuration

[`examples/custom_accelerator.py`](examples/custom_accelerator.py) shows how
to change accelerator memory bandwidth, interconnect settings and parallelism.
The examples use NVIDIA GPU configurations as a reference. The concrete
hardware and workload are defined in the script. Each run prints latency
and system throughput.

1. Run the baseline:
   ```bash
   python examples/custom_accelerator.py
   ```
2. Change per-GPU HBM bandwidth (decimal GB/s):
   ```bash
   python examples/custom_accelerator.py --hbm-bandwidth-gbyteps 2680
   ```
3. Change interconnect bandwidth and per-hop latency:
   ```bash
   python examples/custom_accelerator.py --noc-bandwidth-gbyteps 225 --noc-latency-ns 2000
   ```
4. Compare tensor/data parallelism on the same eight GPUs:
   ```bash
   python examples/custom_accelerator.py --tp 4 --dp 2
   ```

Keep `TP × DP = 8` for this example. `--batch-size` changes the global batch
size. In the script,
`chip.ddr_bandwidth` controls memory bandwidth, `make_custom_profile` builds
the NoC, and `ParallelScheme` selects parallelism.

For hypothetical 3D DRAM designs, use `DramInterfaceConfig` and
`StackedGpuConfig` in [`mosaic.arch.custom_profile`](src/deepstack/mosaic/arch/custom_profile.py).
`total_layers`, `connected_layers`, and `capacity_per_layer_bytes` describe
a custom stacked-memory architecture.
A complete caller-defined configuration is in
[`tests/test_custom_arch_profile.py`](tests/test_custom_arch_profile.py).

## Single-configuration runs and DSE

[`examples/custom_dse.py`](examples/custom_dse.py) runs a single configuration
or a small parallelism search. Its [network configuration](src/deepstack/mosaic/noc/noc_config_set.py)
is ordinary Python, with four nodes and eight devices per node. Edit that
function or override its bandwidth arguments to try another setup.

```bash
# Run one configuration on the example's 32-device system.
python examples/custom_dse.py --tp 8 --pp 4 --dp 1
# Change the inter-node bandwidth.
python examples/custom_dse.py --ib-bandwidth-gbyteps 25
# Search 15 TP/PP/DP combinations and save all results.
python examples/custom_dse.py --dse --output results/custom_dse.csv
```

The single run and search use the same `modeling_decode` entry point as the
decode DSE driver. `TP * PP * DP` stays at 32. `--batch-size` is the global
batch, and microbatch size is `ceil(batch_size / PP)`, following that driver.
STPS is microbatch size divided by the modeled step time. The search reports
estimated per-GPU memory, skips OOM configurations, and sorts feasible results
by STPS. It does not perform kernel tile autotuning or hardware benchmarking.

## Custom NoC topologies

The H200 switch configuration is [`h200x32()`](src/deepstack/mosaic/noc/noc_config_set.py).
[`examples/custom_noc.py`](examples/custom_noc.py) adds ring and mixed
torus/mesh/switch examples using the existing `make_*` constructors:

| Configuration | L3 (outermost) | L2 | L1 (innermost) | Devices |
|---|---|---|---|---|
| `h200x32()` | Singleton switch | 4-port switch | 8-port switch | 32 |
| `ring_switch_32()` | Singleton switch | 4-node ring | 8-port switch | 32 |
| `torus_mesh_switch_64()` | 2 × 2 torus | 2 × 2 mesh | 4-port switch | 64 |

```bash
python examples/custom_noc.py
```

Each function returns `Hierarchy(layers=[L3, L2, L1], ...)`. The device count
is the product of all layer sizes. `make_mesh_or_torus(..., TopoKind.MESH2D)`
builds a mesh; `TopoKind.TORUS2D` enables wraparound links. Other constructors
include `make_ring`, `make_chain`, `make_switch` and `make_all2all`, defined
in [`mosaic.noc.noc_topo`](src/deepstack/mosaic/noc/noc_topo.py).

Edit the functions to change shapes, per-link bandwidth (bytes/s) and
per-hop latency (seconds). The ring and torus examples use illustrative
bandwidth, latency and energy inputs. Pass the returned hierarchy as
`noc_hierarchy` to `modeling_decode` or `modeling_prefill`, with parallelism
matching its device count. The DSE example uses `h200x32()` by default.

## Collectives

The wrappers in [`mosaic.collectives`](src/deepstack/mosaic/collectives) price
one collective on any `Hierarchy` and return `(hop_latency_s, link_time_s,
traffic)` for the fastest algorithm they model. `bytes` is the full tensor on
each device: the buffer an all-reduce reduces, the input a reduce-scatter
splits, or the output an all-gather assembles. Ranks are grouped TP, EP, SP,
CP, DP, PP from the innermost NoC level outwards, so a TP group shares the
innermost switch when it fits there.

```python
from mosaic.collectives import all_gather_wrapper, all_reduce_wrapper, reduce_scatter_wrapper
from mosaic.noc.noc_topo import Hierarchy, PortSpread, make_switch
from mosaic.parallelism import ParallelScheme
from mosaic.utils import Modeling_Granularity

# Four switched nodes of eight devices; bandwidth (bytes/s) and latency (s) are illustrative.
nodes = Hierarchy(
    layers=[make_switch(1, hop_latency=0.0, link_bandwidth=50e9),
            make_switch(4, hop_latency=5e-6, link_bandwidth=50e9),
            make_switch(8, hop_latency=1e-6, link_bandwidth=450e9)],
    port_spread=PortSpread.EVEN, name="4x8",
)
parallel = ParallelScheme(tp=8, dp=4)
granularity = Modeling_Granularity("coarse", True, False)
for wrapper in (all_reduce_wrapper, reduce_scatter_wrapper, all_gather_wrapper):
    hop_s, link_s, _ = wrapper(None, parallel, nodes, granularity, "tp", 64 * 2**20)
    print(f"{wrapper.__name__}: {(hop_s + link_s) * 1e6:.1f} us")
```

## Routing data

The selected routing arrays are packaged with the model:

```python
from mosaic.data.routing import load_routing
prefill, decode = load_routing("qwen3_235b")  # or "deepseek_v3"
```

## Licensing

Source code is Apache-2.0. Three bundled native model libraries have a separate
license; see [LICENSING.md](LICENSING.md).
