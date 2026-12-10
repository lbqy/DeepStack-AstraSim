"""Exercise the Python exporter and the compiled C++ runner together."""

import gzip
import json
import os
from pathlib import Path

import pytest

from mosaic.cosim.perfetto import write_perfetto
from mosaic.cosim.run import measurements, run_astra


def test_round_trip_exchange_uses_independent_directed_links(tmp_path):
    default = Path(__file__).resolve().parents[1] / "integrations/astra/build/bin/deepstack_astra_mesh"
    binary = Path(os.environ.get("ASTRA_MESH_BIN", default))
    if not binary.is_file():
        pytest.skip("Build the ASTRA mesh executable to run the cross-language test")
    config = dict(rows=1, cols=2, bandwidth_gbyteps=50, latency_ns=5)
    events = [
        {"kind": "compute", "name": "before", "duration_s": 125e-9},
        {"kind": "exchange", "name": "peers", "messages": [(0, 1, 1000), (1, 0, 1000)]},
        {"kind": "compute", "name": "after", "duration_s": 375e-9},
    ]
    result = run_astra(config, events, tmp_path, binary)
    assert result["sent_bytes"] == result["mesh_link_bytes"] == 2000
    assert [rank["compute_ns"] for rank in result["ranks"]] == [500, 500]
    assert result["makespan_ns"] == 525


def test_actual_overlap_is_exported_on_separate_perfetto_tracks(tmp_path):
    default = Path(__file__).resolve().parents[1] / "integrations/astra/build/bin/deepstack_astra_mesh"
    binary = Path(os.environ.get("ASTRA_MESH_BIN", default))
    if not binary.is_file():
        pytest.skip("Build the ASTRA mesh executable to run the cross-language test")
    config = dict(rows=1, cols=2, bandwidth_gbyteps=50, latency_ns=5, batch_size=1)
    events = [
        dict(id=1, deps=[], kind="compute", name="produce", duration_s=125e-9),
        dict(id=2, deps=[1], kind="exchange", name="exchange", messages=[(0, 1, 1000), (1, 0, 1000)]),
        dict(id=3, deps=[1], kind="compute", name="independent", duration_s=375e-9),
        dict(id=4, deps=[2, 3], kind="compute", name="consume", duration_s=125e-9),
    ]
    result = run_astra(config, events, tmp_path, binary, record_activity=True)
    row = measurements(config, events, 0, result)
    assert result["makespan_ns"] == row["compute_ns"] == 625
    assert row["overlap_ns"] == row["communication_busy_ns"] == 25
    assert row["exposed_communication_ns"] == row["idle_ns"] == 0
    activity = json.loads((tmp_path / "activity.json").read_text())
    path = tmp_path / "perfetto.json.gz"
    write_perfetto(activity, tmp_path / "events.jsonl", path)
    with gzip.open(path, "rt", encoding="utf-8") as trace:
        slices = [e for e in json.load(trace)["traceEvents"] if e["ph"] == "X"]
    transfers = [e for e in slices if e["cat"] == "mesh"]
    assert len(transfers) == 2
    assert all(e["ts"] == 0.125 and e["dur"] == 0.020 and e["args"]["arrival_ns"] == 150 for e in transfers)
    parallel = [e for e in slices if e["pid"] == 1 and e["ts"] == 0.125]
    assert {e["name"] for e in parallel} == {"exchange", "independent"}
    assert len({e["tid"] for e in parallel}) == len(parallel)
