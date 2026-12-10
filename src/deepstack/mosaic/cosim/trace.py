"""Write one length-delimited Chakra execution trace per rank."""

import json
import math
from pathlib import Path

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from google.protobuf.internal.encoder import _VarintBytes


def _schema():
    bundle = descriptor_pb2.FileDescriptorSet.FromString(
        Path(__file__).with_name("chakra_et.desc").read_bytes()
    )
    schema = descriptor_pool.DescriptorPool().Add(bundle.file[0])
    node = message_factory.GetMessageClass(schema.message_types_by_name["Node"])
    metadata = message_factory.GetMessageClass(schema.message_types_by_name["GlobalMetadata"])
    return node, metadata, schema.enum_types_by_name


Node, Metadata, _enums = _schema()
_types = _enums["NodeType"].values_by_name
_collectives = _enums["CollectiveCommType"].values_by_name
DATASET_SPLITS = 4


def collective_sizes(kind, size, ranks):
    """Return logical and padded ASTRA input bytes per rank for its four ring chunks."""
    if int(size) != size or size <= 0:
        raise ValueError(f"Invalid {kind} byte count: {size}")
    logical = int(size)
    if kind == "all_gather":
        if logical % ranks:
            raise ValueError(f"AllGather output {logical} does not split across {ranks} ranks")
        logical //= ranks
    # Every AR/RS stream is further partitioned among the ring ranks.
    alignment = DATASET_SPLITS * (1 if kind == "all_gather" else ranks)
    return logical, ((logical + alignment - 1) // alignment) * alignment


def _encode(stream, message):
    payload = message.SerializeToString()
    stream.write(_VarintBytes(len(payload)))
    stream.write(payload)


def rank_nodes(events, ranks, rank):
    """Map stage dependencies to the local ET nodes that complete each stage."""
    completed_by = {}
    previous = []
    next_id = 1
    tag = 0
    for index, stage in enumerate(events, 1):
        stage_id = stage.get("id", index)
        if stage_id in completed_by:
            raise ValueError(f"Duplicate stage id {stage_id}")
        parents = previous
        if "deps" in stage:
            unknown = [dep for dep in stage["deps"] if dep not in completed_by]
            if unknown:
                raise ValueError(f"Stage {stage_id} depends on unknown or later stages {unknown}")
            parents = list(dict.fromkeys(node_id for dep in stage["deps"] for node_id in completed_by[dep]))
        kind = stage["kind"]
        name = stage["name"]
        operations = []
        audit = {key: stage[key] for key in ("wave_index", "wave_count", "bytes_per_destination")
                 if key in stage}
        if kind == "compute":
            ns = math.ceil(stage["duration_s"] * 1e9)
            if stage["duration_s"] < 0:
                raise ValueError(f"Negative duration in {name}")
            if ns:
                operations.append(("COMP_NODE", {"duration_ns": ns}))
        elif kind in {"all_gather", "reduce_scatter", "all_reduce"}:
            logical, padded = collective_sizes(kind, stage["bytes"], ranks)
            audit["logical_input_bytes"] = logical
            if ranks > 1:
                operations.append(("COMM_COLL_NODE", {
                    "comm_type": _collectives[kind.upper()].number, "comm_size": padded
                }))
        elif kind == "exchange":
            for src, dst, size in stage["messages"]:
                tag += 1
                if not (0 <= src < ranks and 0 <= dst < ranks and size > 0 and int(size) == size):
                    raise ValueError(f"Invalid message in {name}: {(src, dst, size)}")
                if src != dst and rank in (src, dst):
                    node_type = "COMM_SEND_NODE" if rank == src else "COMM_RECV_NODE"
                    operations.append((node_type, {
                        "comm_src": int(src), "comm_dst": int(dst),
                        "comm_size": int(size), "comm_tag": tag
                    }))
        else:
            raise ValueError(f"Unsupported communication stage {kind!r} in {name}")
        children = []
        for node_type, attributes in operations:
            node = Node(id=next_id, type=_types[node_type].number, name=name, data_deps=parents)
            node.attr.add(name="is_cpu_op", bool_val=False)
            for key, value in attributes.items():
                field = "uint32_val" if key in {"comm_src", "comm_dst", "comm_tag"} else "uint64_val"
                node.attr.add(name=key, **{field: value})
            children.append(next_id)
            next_id += 1
            yield node, {"rank": rank, "id": node.id, "stage_id": stage_id, "name": name, "kind": kind,
                         "node_type": node_type, "deps": parents, **attributes, **audit}
        previous = children or parents
        completed_by[stage_id] = previous


def write_traces(events, ranks, output):
    prefix = output / "decode"
    with (output / "events.jsonl").open("w", encoding="utf-8") as audit:
        for rank in range(ranks):
            with (output / f"decode.{rank}.et").open("wb") as et:
                _encode(et, Metadata(version="0.0.4"))
                for node, record in rank_nodes(events, ranks, rank):
                    _encode(et, node)
                    audit.write(json.dumps(record, separators=(",", ":")) + "\n")
    return prefix
