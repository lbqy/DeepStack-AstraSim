"""Check the on-disk Chakra interface against the pinned protobuf schema."""

from google.protobuf.internal.decoder import _DecodeVarint32
import pytest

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
