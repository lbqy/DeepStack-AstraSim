"""RMSNorm overlap must communicate complete, independent token reductions."""

import json
import os
from pathlib import Path

import pytest

from mosaic.cosim.capture import capture_collectives, capture_stage
from mosaic.cosim.decode import _run_stage, make_mesh, make_reference_chip


def _rms_arguments(batch, overlap):
    from mosaic.llm_arch import Llama3_8b
    from mosaic.parallelism import ParallelScheme
    from mosaic.utils import Modeling_Granularity

    model = Llama3_8b()
    return dict(bs=batch, seq=1, hidden=model.hidden_size, parallel=ParallelScheme(tp=8),
                rms_norm_bytes=model.rms_norm_bytes,
                granularity=Modeling_Granularity("coarse", overlap, False, False),
                single_chip=make_reference_chip("default"),
                noc_hierarchy=make_mesh(2, 4, 100.0, 10.0))


@pytest.mark.parametrize("batch,waves", [(1, 1), (8, 1), (64, 8)])
def test_real_rms_producer_records_complete_scalar_tiles_without_changing_time(batch, waves):
    from mosaic.llm.rms_norm.rms_norm_coarse import rms_norm_coarse_stage1
    from mosaic.op_dtype.reduce_wrapper import get_default_tiling
    from mosaic.utils import OpBytes, Tensor_Loc

    arguments = _rms_arguments(batch, False)
    rms_bytes = arguments["rms_norm_bytes"]
    mean_bytes = OpBytes(
        input1=Tensor_Loc(rms_bytes.input1.dtype, "smem", [batch, 1, 512]),
        input2=None, output=Tensor_Loc(rms_bytes.input1.dtype, "ddr", [batch, 1, 1]))
    out_shape, reduction_shape, _, _, out_tile, _, _ = get_default_tiling(
        mean_bytes, arguments["single_chip"])
    # A TB reduces all 512 local hidden elements for one token, not one
    # fragment of the hidden reduction. Different output tokens are independent.
    assert tuple(out_shape) == (batch, 1)
    assert reduction_shape == [512]
    assert out_tile == [1, 1]

    unobserved = rms_norm_coarse_stage1(**arguments)
    with capture_stage() as producer, capture_collectives() as communication:
        observed = rms_norm_coarse_stage1(**arguments)
    assert observed == unobserved
    assert producer["layouts"] == [{
        "kind": "independent_reduction_rows", "rows": batch, "row_tile": 1,
        "element_bytes": 2, "sm_count": 8,
    }]
    assert producer["boundaries"][0]["waves"] == waves
    # Preserve the current operator wrapper's FP16 communication byte count,
    # although its internal mean tensor is FP32; this hook does not change it.
    assert communication[0]["bytes"] == batch * 2


def _rms_events(batch, overlap):
    from mosaic.llm.rms_norm.rms_norm_coarse import rms_norm_coarse_stage1

    return _run_stage("rms/reduce_mean", rms_norm_coarse_stage1,
                      overlap="waves" if overlap else "none",
                      **_rms_arguments(batch, overlap))[0]


@pytest.mark.parametrize("batch", [1, 8])
def test_single_wave_rms_keeps_the_serial_dependency_and_byte_count(batch):
    serial, waves = _rms_events(batch, False), _rms_events(batch, True)
    assert waves == serial
    assert [event["kind"] for event in waves] == ["compute", "all_reduce"]
    assert waves[1]["deps"] == [waves[0]["name"]]
    assert waves[1]["bytes"] == batch * 2


def test_multi_wave_rms_preserves_every_logical_scalar_and_compute_duration():
    serial, waves = _rms_events(64, False), _rms_events(64, True)
    computation = [event for event in waves if event["kind"] == "compute"]
    communication = [event for event in waves if event["kind"] == "all_reduce"]
    assert len(computation) == len(communication) == 8
    assert sum(event["duration_s"] for event in computation) == pytest.approx(serial[0]["duration_s"])
    assert sum(event["bytes"] for event in communication) == serial[1]["bytes"] == 128
    covered = []
    for index, (compute, comm) in enumerate(zip(computation, communication)):
        assert comm["output_partition"] == "complete_reduction_rows"
        assert comm["output_row_range"] == [index * 8, (index + 1) * 8]
        assert comm["bytes"] == 8 * comm["element_bytes"] == 16
        covered.extend(range(*comm["output_row_range"]))
        assert compute["deps"] == ([computation[index - 1]["name"]] if index else [])
        assert comm["deps"] == [compute["name"]] + ([communication[index - 1]["name"]] if index else [])
    assert covered == list(range(64))


def test_real_rms_wave_dag_exposes_actual_astra_overlap(tmp_path):
    from mosaic.cosim.run import run_astra

    default = Path(__file__).resolve().parents[1] / "integrations/astra/build/bin/deepstack_astra_mesh"
    binary = Path(os.environ.get("ASTRA_MESH_BIN", default))
    if not binary.is_file():
        pytest.skip("Build the ASTRA mesh executable to run the RMS integration test")
    events = _rms_events(64, True)
    by_name = {event["name"]: index for index, event in enumerate(events, 1)}
    events = [{**event, "id": by_name[event["name"]],
               "deps": [by_name[parent] for parent in event["deps"]]} for event in events]
    result = run_astra(dict(rows=2, cols=4, bandwidth_gbyteps=100.0, latency_ns=10.0),
                       events, tmp_path, binary, record_activity=True)
    assert all(rank["overlap_ns"] > 0 for rank in result["ranks"])
    activity = json.loads((tmp_path / "activity.json").read_text())
    for rank in range(8):
        nodes = [node for node in activity["nodes"] if node["rank"] == rank]
        assert len(nodes) == 16
        by_id = {node["node_id"]: node for node in nodes}
        for event in events:
            assert all(by_id[parent]["end_ns"] <= by_id[event["id"]]["start_ns"]
                       for parent in event["deps"])
