# DeepStack–ASTRA-sim

This fork models dense Llama decode on an array of 3D DRAM-stacked dies.
DeepStack supplies the duration of local computation including DRAM service.
ASTRA-sim executes the per-rank Chakra DAG and models contention on a row-first,
two-dimensional mesh with independent directed links. Decode supports serial
execution and wave-level overlap of local computation with ring collectives.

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
| `summary.json`, `astra.json` | The summary uses the last-finishing rank (lowest rank on a tie). `communication_busy_ns` is the union of its communication intervals, `overlap_ns` is the intersection with compute, and `exposed_communication_ns` is the remainder. `communication_ns` is an alias for exposed communication. Compute + exposed communication + idle equals the rank finish time. `astra.json` includes every rank. |
| `perfetto.json.gz` | Open the compressed file in [Perfetto UI](https://ui.perfetto.dev). Expand a die and search for `down_projection/wave` to see compute and communication on separate tracks. The mesh process shows each physical transmission, with queue wait, bytes and arrival time in its arguments. |
| `link_hotspots.png`, `.csv`, `.json` | Each arrow is a directed physical link. Color is its whole-run average bandwidth utilization divided by the maximum across this run. Arrow labels show the absolute percentage of rated bandwidth. The plot also reports peak bandwidth and fixed-window utilization. |
| `activity.json` | The shared source for both exports, with raw simulated timestamps in ns for every node and physical hop. Sub-nanosecond transmissions retain their bytes and appear as instants in Perfetto. |

`deepstack_ms` reports DeepStack's analytical estimate for the requested mode.
`deepstack_serial_ms` always reports its serial estimate. The ASTRA comparison
uses `latency_ms`, which includes queueing, per-wave collective startup and
dependencies.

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
