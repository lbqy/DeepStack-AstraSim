"""Run one fixed dense decode experiment in the ASTRA mesh simulator."""

import csv
import json
import math
import os
import subprocess
from pathlib import Path


DEEPSTACK_REV = "17e21bf54115e11b9e7c6edc0b2d1723d25d022b"
ASTRA_REV = "4ce9ecfe746a3ee5fe47559a11d91644d641fa7f"


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_astra(config, events, output, binary, *, record_activity=False):
    from .trace import DATASET_SPLITS, write_traces

    ranks = config["rows"] * config["cols"]
    prefix = write_traces(events, ranks, output)
    write_json(output / "mesh.json", {
        "rows": config["rows"], "cols": config["cols"],
        "bandwidth_gbyteps": config["bandwidth_gbyteps"], "latency_ns": config["latency_ns"]})
    system = {"scheduling-policy": "LIFO", "endpoint-delay": 10, "active-chunks-per-dimension": 1,
              "preferred-dataset-splits": DATASET_SPLITS, "collective-optimization": "localBWAware",
              "local-mem-bw": 1600, "boost-mode": 0, "roofline-enabled": 0, "replay-only": 0}
    for coll in ("all-reduce", "all-gather", "reduce-scatter", "all-to-all"):
        system[f"{coll}-implementation"] = ["ring"]
    write_json(output / "system.json", system)
    write_json(output / "memory.json", {"memory-type": "NO_MEMORY_EXPANSION"})
    default_binary = Path(__file__).resolve().parents[4] / "integrations/astra/build/bin/deepstack_astra_mesh"
    exe = Path(binary or os.environ.get("ASTRA_MESH_BIN", default_binary)).resolve()
    if not exe.is_file():
        raise FileNotFoundError(f"Build the ASTRA mesh runner or set ASTRA_MESH_BIN: {exe}")
    args = [str(exe), f"--workload-configuration={prefix}", "--system-configuration=system.json",
            "--network-configuration=mesh.json", "--remote-memory-configuration=memory.json",
            "--result-file=astra.json", "--logging-folder=log"]
    if record_activity:
        args.append("--activity-file=activity.json")
    with (output / "astra.log").open("w") as log:
        proc = subprocess.run(args, cwd=output, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"ASTRA exited with code {proc.returncode}. See {output / 'astra.log'}")
    if record_activity and not (output / "activity.json").is_file():
        raise RuntimeError("Missing ASTRA activity. Rebuild the runner with integrations/astra/build.sh")
    return json.loads((output / "astra.json").read_text())


def measurements(config, events, baseline_s, result):
    from .trace import collective_sizes

    ranks = config["rows"] * config["cols"]
    if result["backend"] != "astra-analytical-mesh" or result["astra_commit"] != ASTRA_REV:
        raise RuntimeError("Unexpected ASTRA backend or revision")
    finished = result["ranks"]
    if sorted(rank["rank"] for rank in finished) != list(range(ranks)):
        raise RuntimeError("ASTRA did not finish all ranks")
    last = max(finished, key=lambda rank: rank["finish_ns"])
    duration = last["finish_ns"]
    durations = [stage["duration_s"] * 1e9 for stage in events if stage["kind"] == "compute"]
    compute = sum(math.ceil(t) for t in durations)
    if (duration != result["makespan_ns"] or duration < compute or
            any(rank["compute_ns"] != compute for rank in finished)):
        raise RuntimeError("ASTRA compute or finish times disagree with the exported trace")
    for rank in finished:
        if "overlap_ns" not in rank:
            raise RuntimeError("Missing ASTRA timeline statistics. Rebuild with integrations/astra/build.sh")
        if (rank["compute_busy_ns"] != compute or
                rank["communication_busy_ns"] - rank["overlap_ns"] != rank["exposed_communication_ns"] or
                compute + rank["exposed_communication_ns"] + rank["idle_ns"] != rank["finish_ns"]):
            raise RuntimeError(f"Inconsistent ASTRA timeline for rank {rank['rank']}")
    sizes = [collective_sizes(stage["kind"], stage["bytes"], ranks) for stage in events
             if stage["kind"] in {"all_gather", "all_reduce", "reduce_scatter"}]
    point_to_point = sum(size for stage in events if stage["kind"] == "exchange"
                         for src, dst, size in stage["messages"] if src != dst)
    return dict(latency_ms=duration / 1e6, tokens_per_s=config["batch_size"] * 1e9 / duration,
               critical_rank=last["rank"], compute_ns=compute, deepstack_ms=baseline_s * 1e3,
               communication_ns=last["exposed_communication_ns"], communication_busy_ns=last["communication_busy_ns"],
               exposed_communication_ns=last["exposed_communication_ns"], overlap_ns=last["overlap_ns"],
               idle_ns=last["idle_ns"],
               mesh_link_bytes=int(result["mesh_link_bytes"]),
               collective_input_bytes_per_rank=sum(logical for logical, _ in sizes),
               collective_padding_bytes_per_rank=sum(padded - logical for logical, padded in sizes),
               point_to_point_bytes_total=int(point_to_point),
               compute_rounding_ns_per_rank=compute - math.fsum(durations))


def run(values, output, binary=None, *, perfetto=False, hotspots=False, window_ns=1000):
    from .decode import build_decode, configuration

    config = configuration(values)
    if hotspots and (not math.isfinite(window_ns) or window_ns <= 0):
        raise ValueError("hotspot window must be finite and positive")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    with (output / "config.json").open("x", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    model = build_decode(config)
    events = model["events"]
    row = {**config, "status": model["status"], "capacity_bytes": int(model["capacity_bytes"]),
           "footprint_bytes": int(model["footprint_bytes"]), "deepstack_rev": DEEPSTACK_REV,
           "astra_rev": ASTRA_REV, "latency_ms": None, "tokens_per_s": None,
           "critical_rank": None, "compute_ns": None, "communication_ns": None, "deepstack_ms": None,
           "deepstack_serial_ms": None, "communication_busy_ns": None, "exposed_communication_ns": None,
           "overlap_ns": None, "idle_ns": None,
           "max_bandwidth_utilization": None, "max_window_peak_bandwidth_utilization": None,
           "max_window_peak_bandwidth_gbyteps": None,
           "collective_input_bytes_per_rank": None, "collective_padding_bytes_per_rank": None,
           "point_to_point_bytes_total": None, "mesh_link_bytes": None,
           "compute_rounding_ns_per_rank": None}
    if model["status"] == "OK":
        write_json(output / "stages.json", events)
        result = run_astra(config, events, output, binary, record_activity=perfetto or hotspots)
        row.update(measurements(config, events, model["baseline_s"], result))
        row["deepstack_serial_ms"] = model["serial_baseline_s"] * 1000
        write_json(output / "schedule.json", model["overlap_summary"])
        if perfetto or hotspots:
            activity = json.loads((output / "activity.json").read_text(encoding="utf-8"))
            if (activity["schema_version"] != 1 or activity["time_unit"] != "ns" or
                    activity["makespan_ns"] != result["makespan_ns"] or
                    sum(hop["bytes"] for hop in activity["links"]) != result["mesh_link_bytes"]):
                raise RuntimeError("ASTRA activity and result disagree")
            if perfetto:
                from .perfetto import write_perfetto
                write_perfetto(activity, output / "events.jsonl", output / "perfetto.json.gz")
            if hotspots:
                from .hotspots import write_hotspots
                peaks = write_hotspots(activity, output, window_ns=window_ns)["summary"]
                for field in ("max_bandwidth_utilization", "max_window_peak_bandwidth_utilization",
                              "max_window_peak_bandwidth_gbyteps"):
                    row[field] = peaks[field]
    elif model["status"] != "OOM":
        raise ValueError(f"Unexpected model status: {model['status']}")
    write_json(output / "summary.json", row)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    return row
