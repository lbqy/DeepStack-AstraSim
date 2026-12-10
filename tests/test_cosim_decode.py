"""Semantic checks for the DeepStack-to-network workload boundary."""

import math

import pytest

from mosaic.cosim.capture import capture_collectives
from mosaic.cosim.decode import configuration, _run_stage, build_decode, make_mesh, make_reference_chip


@pytest.mark.parametrize("config", [
    {"rows": 3, "cols": 2}, {"rows": 4, "cols": 4},
    {"model": "moe"}, {"batch_size": 0}, {"kv_length": 131073},
    {"bandwidth_gbyteps": 0}, {"latency_ns": -1}, {"dram": "quarter"},
    {"tp": 4}, {"rows": True},
])
def test_unsupported_configuration_is_rejected_before_loading_reference_model(config):
    with pytest.raises(ValueError):
        configuration(config)


def test_stage_accounting_rejects_missing_work():
    def stage(*, stats):
        stats.append_hete([1e-6])
        return 2e-6

    with pytest.raises(ValueError, match="differs from DeepStack"):
        _run_stage("missing_work", stage)


def test_collective_capture_records_selected_call_once():
    from mosaic.collectives import all_gather_wrapper, all_reduce_wrapper, reduce_scatter_wrapper
    from mosaic.parallelism import ParallelScheme
    from mosaic.utils import Modeling_Granularity

    parallel = ParallelScheme(tp=4)
    hierarchy = make_mesh(2, 2, 64.0, 10.0)
    granularity = Modeling_Granularity("coarse", False, False)
    wrappers = (all_reduce_wrapper, reduce_scatter_wrapper, all_gather_wrapper)
    with capture_collectives() as events:
        durations = [wrapper(None, parallel, hierarchy, granularity, "tp", 4096)
                     for wrapper in wrappers]
    assert [event["kind"] for event in events] == ["all_reduce", "reduce_scatter", "all_gather"]
    assert [event["bytes"] for event in events] == [4096, 4096, 4096]
    for event, (hop, transfer, _) in zip(events, durations):
        assert event["baseline_s"] == pytest.approx(hop + transfer)
    # DeepStack's all-gather byte count denotes the final full buffer; the
    # network adapter must convert this to 1024 input bytes per participating rank.
    assert events[-1]["bytes"] // parallel.tp == 1024


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_swiglu_capacity_counts_the_full_down_projection_width(tp):
    from mosaic.llm.swiglu.swiglu_top import get_swiglu_footprint
    from mosaic.llm_arch import Llama3_8b
    from mosaic.parallelism import ParallelScheme

    model = Llama3_8b()
    hidden, up = model.hidden_size, model.dense_ffn_arch.up_hidden
    _, weights = get_swiglu_footprint(
        1, 1, hidden, up, ParallelScheme(tp=tp), model.dense_ffn_arch.swiglu_bytes,
    )
    # W_up and W_gate have shape [hidden, up/TP], W_down [up/TP, hidden].
    assert int(weights) == 3 * hidden * math.ceil(up / tp) * 2


def test_dense_trace_matches_existing_serial_entry_point():
    from mosaic.dse_space.dse_framework_multi_process_v4_decode_dump_stats import modeling_decode
    from mosaic.llm_arch import Llama3_8b
    from mosaic.parallelism import ParallelScheme
    from mosaic.utils import Modeling_Granularity

    config = dict(model="llama3_8b", rows=2, cols=4, batch_size=1, kv_length=2048,
                  bandwidth_gbyteps=64.0, latency_ns=10.0, dram="default")
    result = build_decode(config)
    assert result["status"] == "OK", "reference default must fit the documented smoke workload"
    parallel = ParallelScheme(tp=8)
    times, _, _ = modeling_decode(
        model_arch=Llama3_8b(), bs=1, seq=1, cached_kv_list=[2048],
        moe_parallel=parallel, non_moe_parallel=parallel,
        single_chip=make_reference_chip("default"), noc_hierarchy=make_mesh(2, 4, 64.0, 10.0),
        granularity=Modeling_Granularity("coarse", False, False, False),
        routing_array=None, tp_transform_moe="none",
    )
    assert result["baseline_s"] == pytest.approx(times[0][-1], rel=1e-10)
    events = result["events"]
    assert sum(event["kind"] == "compute" for event in events) == 14 * 32
    assert sum(event["kind"] == "all_reduce" for event in events) == 5 * 32
    assert sum(event["kind"] == "reduce_scatter" for event in events) == 32
    first_layer = [event for event in events if event["name"].startswith("layer000/")]
    names = [event["name"] for event in first_layer]
    assert names.index("layer000/attention/qkv_rope") < names.index("layer000/attention/attention")
    assert names.index("layer000/attention/attention") < names.index("layer000/attention/out_projection")
    assert sum("residual/" in name for name in names) == 2
    assert len({event["name"] for event in events}) == len(events)
    replay = sum(event.get("duration_s", event.get("baseline_s")) for event in events)
    assert replay == pytest.approx(result["baseline_s"], rel=1e-10)


def test_oom_returns_no_trace_or_latency(monkeypatch):
    from mosaic.cosim import decode

    class SmallChip:
        ddr_capacity = 1

    monkeypatch.setattr(decode, "make_reference_chip", lambda dram: SmallChip())
    result = build_decode({})
    assert result["status"] == "OOM"
    assert result["footprint_bytes"] > result["capacity_bytes"]
    assert result["events"] == []
    assert result["baseline_s"] is None


def test_dram_connectivity_preserves_physical_capacity():
    default = make_reference_chip("default")
    half = make_reference_chip("half")
    full = make_reference_chip("full")
    assert half.ddr_capacity == full.ddr_capacity == default.ddr_capacity
    assert half.dram_active_layers == max(1, int(default.dram_layers_per_cluster) // 2)
    assert full.dram_active_layers == default.dram_layers_per_cluster
