"""Build a serial dense-decode workload from DeepStack's actual operator stages.

The supported configuration has one TP group, no FSDP, and no compute/network
overlap. Each returned event is a symmetric per-rank template; names already
include the layer index. Device-local durations include the DRAM model. The
network simulator must only simulate the separate communication events.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral, Real

from .capture import capture_collectives


DEFAULT_CONFIG = {
    "model": "llama3_8b",
    "rows": 2,
    "cols": 4,
    "batch_size": 1,
    "kv_length": 2048,
    "bandwidth_gbyteps": 100.0,  # Decimal GB/s.
    "latency_ns": 10.0,
    "dram": "default",
}


def configuration(config):
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"unsupported decode configuration fields: {sorted(unknown)}")
    cfg = DEFAULT_CONFIG | dict(config)
    if cfg["model"] not in ("llama3_8b", "llama3_70b"):
        raise ValueError("model must be llama3_8b or llama3_70b")
    if cfg["dram"] not in ("default", "half", "full"):
        raise ValueError("dram must be default, half, or full")
    for key in ("rows", "cols", "batch_size", "kv_length"):
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
        cfg[key] = int(value)
    if cfg["rows"] * cfg["cols"] not in (1, 2, 4, 8):
        raise ValueError("mesh must contain 1, 2, 4, or 8 ranks (one TP group)")
    if cfg["kv_length"] > 131072:
        raise ValueError("kv_length exceeds the supported Llama context length")
    for key in ("bandwidth_gbyteps", "latency_ns"):
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
        if value < 0 or (key == "bandwidth_gbyteps" and value == 0):
            raise ValueError(f"{key} is outside its valid range")
        cfg[key] = float(value)
    return cfg


@dataclass
class _StageStats:
    """The append-only subset used by the supported real operator stages."""

    compute_times: list[float] = field(default_factory=list)
    comm_time_s: float = 0.0

    def append_hete(self, row, n=1.0):
        self.compute_times.append(float(row[0]) * n)

    def append_hete_list(self, rows, n=1.0):
        for row in rows:
            self.append_hete(row, n)

    def append_traffic(self, traffic, hop_time_s=0.0, link_time_s=0.0,
                       comm_time_s=None, n=1.0):
        duration = hop_time_s + link_time_s if comm_time_s is None else comm_time_s
        self.comm_time_s += float(duration) * n


def _same_time(actual, expected, name):
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-15):
        raise ValueError(f"{name}: event duration {actual} differs from DeepStack {expected}")


def _run_stage(name, function, **kwargs):
    stats = _StageStats()
    with capture_collectives() as communication:
        baseline_s = float(function(stats=stats, **kwargs))
    compute_s = math.fsum(stats.compute_times)
    comm_s = math.fsum(event["baseline_s"] for event in communication)
    _same_time(comm_s, stats.comm_time_s, name + "/communication")
    _same_time(compute_s + comm_s, baseline_s, name)
    if len(communication) > 1:
        raise ValueError(f"{name}: multiple communication boundaries need explicit staging")
    if not math.isfinite(compute_s) or compute_s < 0:
        raise ValueError(f"{name}: invalid device-local duration {compute_s}")
    events = [{"name": name, "kind": "compute", "duration_s": compute_s}]
    for event in communication:
        events.append({"name": name + "/" + event["kind"], **event})
    return events, baseline_s


def make_mesh(rows, cols, bandwidth_gbyteps, latency_ns):
    """Use one physical chip per mesh node and two empty outer NoC levels."""
    from mosaic.noc.noc_topo import (
        Hierarchy, PortSpread, TopoKind, make_mesh_or_torus, make_switch,
    )

    bandwidth = bandwidth_gbyteps * 1e9
    return Hierarchy(
        layers=[
            make_switch(1, hop_latency=0.0, link_bandwidth=bandwidth),
            make_switch(1, hop_latency=0.0, link_bandwidth=bandwidth),
            make_mesh_or_torus(rows, cols, TopoKind.MESH2D,
                               hop_latency=latency_ns * 1e-9,
                               link_bandwidth=bandwidth),
        ],
        port_spread=PortSpread.EVEN,
        name=f"cosim_mesh_{rows}x{cols}",
    )


def make_reference_chip(dram):
    """Select an existing reference point; vary connectivity, never capacity."""
    from mosaic.arch import stacked_gpu_base

    chip = stacked_gpu_base()
    if dram != "default":
        total = int(chip.dram_layers_per_cluster)
        active = max(1, total // 2) if dram == "half" else total
        chip = chip.with_dram(total, active)
    return chip


def build_decode(config):
    """Return capacity status, ordered events, and the DeepStack serial baseline.

    Communication ``bytes`` retains DeepStack semantics: all-reduce and
    reduce-scatter inputs, all-gather final output. ``baseline_s`` on a
    communication event is diagnostic only, not an ASTRA replay duration.
    An OOM result contains no events and ``baseline_s=None``.
    """
    cfg = configuration(config)
    # Lazy imports allow the caller to attach an intact local reference artifact
    # before any native-backed DeepStack runner is imported.
    import numpy as np
    import torch
    from mosaic.dse_space.dse_framework_multi_process_v4_decode_dump_stats import (
        get_max_footprint_decode,
    )
    from mosaic.llm_arch import Llama3_8b, Llama3_70b
    from mosaic.llm.rms_norm.rms_norm_coarse import (
        rms_norm_coarse_stage1, rms_norm_coarse_stage2, rms_norm_coarse_stage3,
    )
    from mosaic.llm.gqa.gqa_decode_coarse import (
        gqa_decode_coarse_stage1, gqa_decode_coarse_stage4, gqa_decode_coarse_stage5,
    )
    from mosaic.llm.swiglu.swiglu_coarse import (
        swiglu_coarse_stage1, swiglu_coarse_stage2, swiglu_coarse_stage3,
    )
    from mosaic.llm.add_residual.add_residual_coarse import add_residual_coarse
    from mosaic.parallelism import ParallelScheme
    from mosaic.utils import Modeling_Granularity

    np.random.seed(0)
    torch.set_num_threads(1)
    model = {"llama3_8b": Llama3_8b, "llama3_70b": Llama3_70b}[cfg["model"]]()
    chip = make_reference_chip(cfg["dram"])
    parallel = ParallelScheme(tp=cfg["rows"] * cfg["cols"])
    footprint = get_max_footprint_decode(
        model, cfg["batch_size"], 1, cfg["kv_length"], parallel, parallel,
        tp_transform_moe="none",
    )
    footprint_bytes = sum(int(value) for value in footprint)
    result = {
        "status": "OOM" if footprint_bytes > chip.ddr_capacity else "OK",
        "capacity_bytes": int(chip.ddr_capacity),
        "footprint_bytes": footprint_bytes,
        "events": [],
        "baseline_s": None,
        "config": cfg,
    }
    if result["status"] == "OOM":
        return result

    noc = make_mesh(cfg["rows"], cfg["cols"], cfg["bandwidth_gbyteps"], cfg["latency_ns"])
    granularity = Modeling_Granularity("coarse", False, False, False)
    common = dict(bs=cfg["batch_size"], seq=1, hidden=model.hidden_size,
                  parallel=parallel, granularity=granularity,
                  single_chip=chip, noc_hierarchy=noc)
    rms_args = common | {"rms_norm_bytes": model.rms_norm_bytes}
    gqa_args = common | dict(
        num_head=model.gqa_arch.num_head, num_kv_head=model.gqa_arch.num_kv_head,
        head_dim=model.gqa_arch.head_dim, atten_parallel=parallel,
        atten_bytes=model.gqa_arch.atten_bytes,
    )
    ffn_args = common | dict(up_hidden=model.dense_ffn_arch.up_hidden,
                            swiglu_bytes=model.dense_ffn_arch.swiglu_bytes)

    def stages(specs):
        events, durations = [], []
        for name, fn, arguments in specs:
            part, duration = _run_stage(name, fn, **arguments)
            events.extend(part)
            durations.append(duration)
        return events, math.fsum(durations)

    rms_events, rms_s = stages([
        ("reduce_mean", rms_norm_coarse_stage1, rms_args),
        ("normalize", rms_norm_coarse_stage2, rms_args),
        ("scale", rms_norm_coarse_stage3, rms_args),
    ])
    attention_events, attention_s = stages([
        ("qkv_rope", gqa_decode_coarse_stage1, gqa_args),
        ("attention", gqa_decode_coarse_stage4,
         gqa_args | {"cached_kv": cfg["kv_length"]}),
        ("out_projection", gqa_decode_coarse_stage5,
         gqa_args | {"next_parallel": parallel}),
    ])
    ffn_events, ffn_s = stages([
        ("up_projection", swiglu_coarse_stage1, ffn_args),
        ("gate", swiglu_coarse_stage2, ffn_args),
        ("down_projection", swiglu_coarse_stage3,
         ffn_args | {"next_parallel": parallel}),
    ])
    residual_s, residual_stats = add_residual_coarse(
        **common, next_parallel=parallel, add_residual_bytes=model.add_residual_bytes,
    )
    _same_time(residual_stats.compute_time_s, residual_s, "residual")
    _same_time(residual_stats.comm_time_s, 0.0, "residual/communication")
    residual_events = [{"name": "add", "kind": "compute", "duration_s": float(residual_s)}]

    # The old entry point evaluates reusable operator templates in a different
    # order. Here dependencies follow a real Transformer layer and reuse each
    # template exactly once per corresponding operation.
    layer = [
        ("attention_norm", rms_events), ("attention", attention_events),
        ("attention_residual", residual_events), ("ffn_norm", rms_events),
        ("ffn", ffn_events), ("ffn_residual", residual_events),
    ]
    for index in range(model.num_layer):
        for operation, events in layer:
            for event in events:
                result["events"].append({
                    **event,
                    "name": f"layer{index:03d}/{operation}/{event['name']}",
                })
    result["baseline_s"] = model.num_layer * (
        2 * rms_s + attention_s + ffn_s + 2 * residual_s
    )
    replay_s = math.fsum(
        event["duration_s"] if event["kind"] == "compute" else event["baseline_s"]
        for event in result["events"]
    )
    _same_time(replay_s, result["baseline_s"], "full_decode")
    return result
