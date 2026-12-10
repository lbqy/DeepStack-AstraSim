"""Build a dense-decode DAG from DeepStack's actual operator stages.

The supported configuration has one TP group and no FSDP. Optional overlap
pipelines complete output tiles with their collectives. Each returned event is
a symmetric per-rank template; names already
include the layer index. Device-local durations include the DRAM model. The
network simulator must only simulate the separate communication events.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral, Real

from .capture import capture_collectives, capture_stage


DEFAULT_CONFIG = {
    "model": "llama3_8b",
    "rows": 2,
    "cols": 4,
    "batch_size": 1,
    "kv_length": 2048,
    "bandwidth_gbyteps": 100.0,  # Decimal GB/s.
    "latency_ns": 10.0,
    "dram": "default",
    "overlap": "none",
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
    if cfg["overlap"] not in ("none", "waves"):
        raise ValueError("overlap must be none or waves")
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


def _boundary_time(boundary):
    """The original DeepStack approximation, not a replay of the event DAG."""
    from mosaic.utils.get_comp_comm_e2e_time import get_comp_comm_e2e_time

    return get_comp_comm_e2e_time(
        compute_time=boundary["compute_s"], network_hop_latency=boundary["hop_s"],
        network_link_time=boundary["link_s"], waves=boundary["waves"], overlap=boundary["enabled"],
    )


def _projection_wave_bytes(layout, communication, waves):
    """Return rank-balanced RS slices made only of completed output tiles.

    A tile spans all M rows. Each destination owns hidden/ranks columns in
    every row, matching the residual/RMSNorm input layout. A wave visits one
    complete tile in every destination's column range before a second tile in
    any range. The collective input is packed as [rank, rows, shard_columns],
    so every RS result preserves that rank's column shard across all tokens.
    This rank-major packing is assumed to have no additional cost.
    """
    if communication["kind"] != "reduce_scatter":
        return [], "unsupported_collective_layout"
    if waves <= 1:
        return [], "single_wave"
    if layout is None:
        return [], "output_schedule_not_available"
    rows, columns, tm, tn, width, sms, ranks = (layout[key] for key in (
        "rows", "columns", "tile_rows", "tile_columns", "element_bytes", "sm_count", "ranks"))
    if rows != tm or columns % tn:
        return [], "requires_one_unpadded_row_tile"
    if rows * columns * width != communication["bytes"]:
        return [], "producer_and_collective_shape_differ"
    tile_group = ranks
    if columns % ranks or (columns // ranks) % tn:
        return [], "tile_crosses_destination_shard"
    if sms < tile_group or sms % tile_group:
        return [], "wave_cannot_complete_all_destinations"
    tiles = columns // tn
    if math.ceil(tiles / sms) != waves:
        return [], "producer_wave_count_differs"
    chunks = [rows * min(sms, tiles - begin) * tn * width
              for begin in range(0, tiles, sms)]
    if any(size % (ranks * width) for size in chunks):
        return [], "wave_does_not_preserve_complete_rank_elements"
    return chunks, "rank_balanced_output_tiles"


def _projection_wave_columns(layout):
    """The explicit N-tile order used by the optional scheduling assumption."""
    ranks = layout["ranks"]
    tn, sms = layout["tile_columns"], layout["sm_count"]
    groups = ranks
    tiles_per_group = layout["columns"] // tn // groups
    order = [group * tiles_per_group + offset
             for offset in range(tiles_per_group) for group in range(groups)]
    return [[[column * tn, (column + 1) * tn] for column in order[start:start + sms]]
            for start in range(0, len(order), sms)]


def _reduction_wave_bytes(layout, communication, waves):
    """Partition across complete token scalars, never within a reduction."""
    if communication["kind"] != "all_reduce":
        return [], "unsupported_collective_layout"
    if waves <= 1:
        return [], "single_wave"
    rows, tile, width, sms = (layout[key] for key in
                             ("rows", "row_tile", "element_bytes", "sm_count"))
    if rows % tile:
        return [], "requires_unpadded_reduction_rows"
    if rows * width != communication["bytes"]:
        return [], "producer_and_collective_shape_differ"
    if math.ceil((rows // tile) / sms) != waves:
        return [], "producer_wave_count_differs"
    return [min(sms * tile, rows - start) * width for start in range(0, rows, sms * tile)], "complete_reduction_rows"


def _run_stage(name, function, *, overlap="none", reports=None, **kwargs):
    stats = _StageStats()
    with capture_collectives() as communication, capture_stage() as captured:
        baseline_s = float(function(stats=stats, **kwargs))
    compute_s = math.fsum(stats.compute_times)
    comm_s = math.fsum(event["baseline_s"] for event in communication)
    _same_time(comm_s, stats.comm_time_s, name + "/communication")
    if len(communication) > 1:
        raise ValueError(f"{name}: multiple communication boundaries need explicit staging")
    if not math.isfinite(compute_s) or compute_s < 0:
        raise ValueError(f"{name}: invalid device-local duration {compute_s}")
    boundary = None
    if communication:
        if len(captured["boundaries"]) != 1:
            raise ValueError(f"{name}: expected one compute/communication boundary")
        boundary = captured["boundaries"][0]
        _same_time(boundary["compute_s"], compute_s, name + "/producer")
        _same_time(boundary["hop_s"] + boundary["link_s"], comm_s, name + "/network")
        _same_time(_boundary_time(boundary), baseline_s, name)
    else:
        _same_time(compute_s, baseline_s, name)

    chunks, reason = [], "no_collective"
    if communication:
        if len(captured["layouts"]) > 1:
            raise ValueError(f"{name}: ambiguous producer output layout")
        layout = captured["layouts"][0] if captured["layouts"] else None
        partition = (_reduction_wave_bytes if layout and layout.get("kind") == "independent_reduction_rows"
                     else _projection_wave_bytes)
        chunks, reason = partition(layout, communication[0], boundary["waves"])
    applied = overlap == "waves" and len(chunks) > 1
    if reports is not None:
        reports.append({
            "name": name, "baseline_s": baseline_s, "serial_baseline_s": compute_s + comm_s,
            "waves": boundary["waves"] if boundary else 1,
            "eligible": len(chunks) > 1, "applied": applied, "reason": reason,
            "wave_bytes": chunks if applied else [],
            "layout": captured["layouts"][0] if captured["layouts"] else None,
        })
    if not applied:
        events = [{"name": name, "kind": "compute", "duration_s": compute_s, "deps": []}]
        for event in communication:
            events.append({"name": name + "/" + event["kind"], **event, "deps": [name]})
        return events, baseline_s

    events = []
    collective = communication[0]
    reduction = layout.get("kind") == "independent_reduction_rows"
    columns = None if reduction else _projection_wave_columns(layout)
    output_row = 0
    previous_compute, previous_comm = None, None
    for index, size in enumerate(chunks):
        compute_name = f"{name}/wave{index}/compute"
        comm_name = f"{name}/wave{index}/{collective['kind']}"
        # Full and partial waves have the same duration in DeepStack's wave
        # abstraction. Preserve its aggregate compute time, including DRAM.
        duration = compute_s / len(chunks)
        events.append({"name": compute_name, "kind": "compute", "duration_s": duration,
                       "deps": [previous_compute] if previous_compute else []})
        if reduction:
            row_end = output_row + size // layout["element_bytes"]
            partition = {"output_partition": "complete_reduction_rows",
                         "output_row_range": [output_row, row_end],
                         "element_bytes": layout["element_bytes"]}
            output_row = row_end
        else:
            partition = {"output_partition": "rank_balanced_output_tiles",
                         "rank_output_layout": "rows_by_hidden_column_shard",
                         "output_rows": layout["rows"], "output_column_ranges": columns[index],
                         "bytes_per_destination": size // layout["ranks"],
                         "element_bytes": layout["element_bytes"]}
        events.append({**collective, "name": comm_name, "bytes": size,
                       "baseline_s": boundary["hop_s"] + boundary["link_s"] * size / collective["bytes"],
                       "deps": [compute_name] + ([previous_comm] if previous_comm else []),
                       "wave_index": index, "wave_count": len(chunks),
                       "producer_stage": name, "source_collective_bytes": collective["bytes"],
                       **partition})
        previous_compute, previous_comm = compute_name, comm_name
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
    """Return capacity status, a DAG, and exact original DeepStack baselines.

    Communication ``bytes`` retains DeepStack semantics: all-reduce and
    reduce-scatter inputs, all-gather final output. ``baseline_s`` on a
    communication event is diagnostic only, not an ASTRA replay duration.
    Event ``id``/``deps`` are one-based event IDs, local to the symmetric rank
    template. ``baseline_s`` is the original whole-model DeepStack approximation
    for the selected overlap flag; ``serial_baseline_s`` always disables overlap.
    The tile DAG is stricter about data readiness than the original approximation.
    An OOM result contains no events and both baselines are ``None``.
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
        "serial_baseline_s": None,
        "overlap_summary": {"mode": cfg["overlap"], "eligible_stages": 0,
                            "applied_stages": 0, "wave_collectives": 0, "stages": []},
        "config": cfg,
    }
    if result["status"] == "OOM":
        return result

    noc = make_mesh(cfg["rows"], cfg["cols"], cfg["bandwidth_gbyteps"], cfg["latency_ns"])
    granularity = Modeling_Granularity("coarse", cfg["overlap"] == "waves", False, False)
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

    stage_reports = []

    def stages(specs):
        events, durations = [], []
        for name, fn, arguments in specs:
            part, duration = _run_stage(name, fn, overlap=cfg["overlap"],
                                        reports=stage_reports, **arguments)
            if events:
                for event in part:
                    if not event["deps"]:
                        event["deps"] = [events[-1]["name"]]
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
    residual_events = [{"name": "add", "kind": "compute", "duration_s": float(residual_s), "deps": []}]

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
            prefix = f"layer{index:03d}/{operation}/"
            incoming = [result["events"][-1]["name"]] if result["events"] else []
            for event in events:
                result["events"].append({
                    **event,
                    "name": prefix + event["name"],
                    "deps": [prefix + dep for dep in event["deps"]] if event["deps"] else incoming,
                })
    name_to_id = {event["name"]: index for index, event in enumerate(result["events"], 1)}
    for event in result["events"]:
        event["id"] = name_to_id[event["name"]]
        event["deps"] = [name_to_id[dep] for dep in event["deps"]]
    result["baseline_s"] = model.num_layer * (
        2 * rms_s + attention_s + ffn_s + 2 * residual_s
    )
    serial_layer = 2 * residual_s
    for report in stage_reports:
        multiplier = 2 if report["name"] in ("reduce_mean", "normalize", "scale") else 1
        serial_layer += multiplier * report["serial_baseline_s"]
    result["serial_baseline_s"] = model.num_layer * serial_layer
    report_rows = []
    for report in stage_reports:
        count = model.num_layer * (2 if report["name"] in ("reduce_mean", "normalize", "scale") else 1)
        report_rows.append(report | {"invocations": count})
    result["overlap_summary"] = {
        "mode": cfg["overlap"],
        "eligible_stages": sum(row["invocations"] for row in report_rows if row["eligible"]),
        "applied_stages": sum(row["invocations"] for row in report_rows if row["applied"]),
        "wave_collectives": sum(row["invocations"] * len(row["wave_bytes"]) for row in report_rows),
        "assumption": "complete independent reduction rows or rank-balanced output tiles; equal compute duration per wave; zero extra packing cost",
        "stages": report_rows,
    }
    if cfg["overlap"] == "none":
        replay_s = math.fsum(event.get("duration_s", event.get("baseline_s")) for event in result["events"])
        _same_time(replay_s, result["baseline_s"], "full_decode")
        _same_time(result["serial_baseline_s"], result["baseline_s"], "serial_baseline")
    return result
