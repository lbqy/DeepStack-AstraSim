"""Exercise the Python exporter and the compiled C++ runner together."""

import os
from pathlib import Path

import pytest

from mosaic.cosim.run import run_astra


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
