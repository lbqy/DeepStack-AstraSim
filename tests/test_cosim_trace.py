"""Check on-disk trace formats and their time and dependency semantics."""

import gzip
import json
from google.protobuf.internal.decoder import _DecodeVarint32
import pytest

from mosaic.cosim.perfetto import write_perfetto
from mosaic.cosim.trace import Metadata, Node, collective_sizes, rank_nodes, write_traces


def test_serial_trace_preserves_nanoseconds_and_input_semantics(tmp_path):
    events = [
        {"name": "compute", "kind": "compute", "duration_s": 2.5e-9},
        {"name": "gather", "kind": "all_gather", "bytes": 1024},
        {"name": "reduce", "kind": "all_reduce", "bytes": 2},
        {"name": "scatter", "kind": "reduce_scatter", "bytes": 1024},
    ]
    write_traces(events, 8, tmp_path)
    payload = (tmp_path / "decode.7.et").read_bytes()
    frames, offset = [], 0
    while offset < len(payload):
        length, offset = _DecodeVarint32(payload, offset)
        frames.append(payload[offset:offset + length])
        offset += length
    assert Metadata.FromString(frames[0]).version == "0.0.4"
    nodes = [Node.FromString(frame) for frame in frames[1:]]
    assert [list(n.data_deps) for n in nodes] == [[], [1], [2], [3]]
    values = [{a.name: getattr(a, a.WhichOneof("value")) for a in n.attr} for n in nodes]
    assert values[0]["duration_ns"] == 3
    assert [v["comm_size"] for v in values[1:]] == [128, 32, 1024]
    assert collective_sizes("all_reduce", 2, 8) == (2, 32)
    with pytest.raises(ValueError, match="does not split"):
        collective_sizes("all_gather", 17, 8)


def test_exchange_matches_peers_and_joins_all_messages():
    events = [{"kind": "compute", "name": "before", "duration_s": 1e-8},
              {"kind": "exchange", "name": "exchange", "messages": [(0, 1, 8), (1, 0, 16)]},
              {"kind": "compute", "name": "after", "duration_s": 1e-8}]
    ranks = [[row for _, row in rank_nodes(events, 2, rank)] for rank in range(2)]
    for rows in ranks:
        assert [r["deps"] for r in rows] == [[], [1], [1], [2, 3]]
    for send, recv in ((ranks[0][1], ranks[1][1]), (ranks[1][2], ranks[0][2])):
        assert send["node_type"] == "COMM_SEND_NODE" and recv["node_type"] == "COMM_RECV_NODE"
        assert (send["comm_tag"], send["comm_size"]) == (recv["comm_tag"], recv["comm_size"])


def test_wave_dag_survives_a_rank_local_empty_stage():
    def compute(i, deps, duration):
        return dict(id=i, deps=deps, name=f"c{i}", kind="compute", duration_s=duration)

    events = [compute(1, [], 2e-9),
              dict(id=2, deps=[1], name="reduce", kind="all_reduce", bytes=128),
              compute(3, [1], 3e-9), compute(4, [2, 3], 0), compute(5, [4], 1e-9)]
    both = [row for _, row in rank_nodes(events, 2, 0)]
    assert [(r["stage_id"], r["deps"]) for r in both] == [(1, []), (2, [1]), (3, [1]), (5, [2, 3])]
    with pytest.raises(ValueError, match="unknown or later"):
        list(rank_nodes([compute(1, [2], 1e-9)], 2, 0))


def test_perfetto_preserves_sub_tick_transmissions(tmp_path):
    (tmp_path / "events.jsonl").write_text("")
    hop = dict(link_src=1, link_dst=0, src_rank=1, dst_rank=0, bytes=1,
               enqueue_ns=101, start_ns=105, serialization_end_ns=105, arrival_ns=115,
               ideal_serialization_ns=0.01, ideal_latency_ns=10)
    activity = dict(network={"rows": 1, "cols": 2}, nodes=[], links=[hop])
    output = tmp_path / "perfetto.json.gz"
    write_perfetto(activity, tmp_path / "events.jsonl", output)
    with gzip.open(output, "rt", encoding="utf-8") as trace:
        events = json.load(trace)["traceEvents"]
    instant, = [e for e in events if e.get("cat") == "mesh"]
    assert (instant["ph"], instant["s"], instant["ts"]) == ("i", "t", 0.105)
    assert instant["args"]["bytes"] == 1
    assert instant["args"]["queued_ns"] == 4
    assert instant["args"]["ideal_serialization_ns"] == 0.01
