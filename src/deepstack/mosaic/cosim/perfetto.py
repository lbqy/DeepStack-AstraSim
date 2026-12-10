"""Export ASTRA's measured intervals in Perfetto's Chrome JSON input format."""

import gzip
import json
from collections import defaultdict


def _label(pid, tid, what, name):
    return {"ph": "M", "pid": pid, "tid": tid, "name": what + "_name", "args": {"name": name}}


def _slice(pid, tid, category, name, start_ns, end_ns, args):
    # Chrome timestamps and durations are in microseconds, including fractional values.
    row = dict(pid=pid, tid=tid, cat=category, name=name, ts=start_ns / 1000, args=args)
    if end_ns == start_ns:
        return dict(row, ph="i", s="t")
    return dict(row, ph="X", dur=(end_ns - start_ns) / 1000)


def _events(activity, node_info):
    network = activity["network"]
    ranks = network["rows"] * network["cols"]
    for rank in range(ranks):
        yield _label(rank + 1, 0, "process", f"Die {rank}")

    # A receive can run alongside a send or another receive. Give overlapping
    # intervals separate lanes so that a viewer never treats them as nested calls.
    lane_ends = defaultdict(list)
    track_ids = {}
    for node in sorted(activity["nodes"], key=lambda n: (n["start_ns"], n["rank"], n["node_id"])):
        rank, ident = node["rank"], node["node_id"]
        info = node_info[rank, ident]
        category = "compute" if info["kind"] == "compute" else "communication"
        start, end = node["start_ns"], node["end_ns"]
        ends = lane_ends[rank, category]
        lane = next((i for i, free in enumerate(ends) if free <= start), len(ends))
        key = (rank, category, lane)
        pid = rank + 1
        if lane == len(ends):
            ends.append(end)
            track_ids[key] = len(track_ids) + 1
            title = category.capitalize() + (f" {lane + 1}" if lane else "")
            yield _label(pid, track_ids[key], "thread", title)
        ends[lane] = end
        details = {"rank": rank, "node_id": ident, "kind": info["kind"],
                   "dependencies": ",".join(map(str, info["deps"]))}
        for field in ("stage_id", "node_type", "wave_index", "wave_count", "bytes_per_destination",
                      "comm_size", "logical_input_bytes", "comm_src", "comm_dst", "comm_tag"):
            if field in info:
                details[field] = info[field]
        yield _slice(pid, track_ids[key], category, info["name"], start, end, details)

    mesh_pid = ranks + 1
    yield _label(mesh_pid, 0, "process", "Die-to-die mesh")
    links = {}
    for hop in activity["links"]:
        edge = (hop["link_src"], hop["link_dst"])
        if edge not in links:
            links[edge] = len(track_ids) + len(links) + 1
            yield _label(mesh_pid, links[edge], "thread", f"Link {edge[0]} → {edge[1]}")
        details = {k: hop[k] for k in ("link_src", "link_dst", "src_rank", "dst_rank", "bytes",
                                       "enqueue_ns", "serialization_end_ns", "arrival_ns",
                                       "ideal_serialization_ns", "ideal_latency_ns")}
        details["queued_ns"] = hop["start_ns"] - hop["enqueue_ns"]
        yield _slice(mesh_pid, links[edge], "mesh", "Transmit",
                     hop["start_ns"], hop["serialization_end_ns"], details)


def write_perfetto(activity, audit_file, output_file):
    """Write a gzip-compressed trace; node and link durations share one simulated clock."""
    with audit_file.open(encoding="utf-8") as audit:
        node_info = {(n["rank"], n["id"]): n for n in map(json.loads, audit)}
    with gzip.open(output_file, "wt", encoding="utf-8", compresslevel=3) as trace:
        trace.write('{"displayTimeUnit":"ns","traceEvents":[')
        for i, event in enumerate(_events(activity, node_info)):
            if i:
                trace.write(",")
            trace.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")))
        trace.write("]}\n")
