"""Run real ASTRA/Chakra integration checks without importing DeepStack.

Requires protobuf==4.25.8 and a built backend. Logs/results stay under --output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def message_types():
    schema = ROOT / ".cache/astra-source/extern/graph_frontend/chakra/schema/protobuf"
    descriptor = schema / "et_def.desc"
    subprocess.run(["protoc", f"--proto_path={schema}", f"--descriptor_set_out={descriptor}",
                    str(schema / "et_def.proto")], check=True)
    definitions = descriptor_pb2.FileDescriptorSet.FromString(descriptor.read_bytes())
    pool = descriptor_pool.DescriptorPool()
    for file in definitions.file:
        pool.Add(file)
    return tuple(message_factory.GetMessageClass(pool.FindMessageTypeByName(f"ChakraProtoMsg.{name}"))
                 for name in ("Node", "GlobalMetadata"))


def encode(stream, message):
    data = message.SerializeToString()
    size = len(data)
    while size > 127:
        stream.write(bytes([(size & 127) | 128]))
        size >>= 7
    stream.write(bytes([size]))
    stream.write(data)


def compute(Node, ident, duration_ns, dependencies=()):
    node = Node(id=ident, name=f"compute-{ident}", type=4, data_deps=dependencies)
    node.attr.add(name="is_cpu_op", bool_val=False)
    node.attr.add(name="duration_ns", uint64_val=duration_ns)
    return node


def collective(Node, ident, kind, size, dependencies=()):
    node = Node(id=ident, name=f"collective-{ident}", type=7, data_deps=dependencies)
    node.attr.add(name="is_cpu_op", bool_val=False)
    node.attr.add(name="comm_type", uint64_val=kind)
    node.attr.add(name="comm_size", uint64_val=size)
    return node


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=HERE / "build/bin/deepstack_astra_mesh")
    parser.add_argument("--output", type=Path, default=ROOT / "results/astra_backend_tests")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    Node, Metadata = message_types()
    results = {}
    activities = {}

    def run(name, traces, *, bandwidth=50.0, latency=5.0, failure=False, activity=False):
        directory = args.output / name
        directory.mkdir(exist_ok=True)
        for rank, nodes in enumerate(traces):
            with (directory / f"workload.{rank}.et").open("wb") as stream:
                encode(stream, Metadata(version="0.0.4"))
                for node in nodes:
                    encode(stream, node)
        mesh = {"rows": 1 if len(traces) == 1 else 2,
                "cols": 1 if len(traces) == 1 else len(traces) // 2,
                "bandwidth_gbyteps": bandwidth, "latency_ns": latency}
        (directory / "mesh.json").write_text(json.dumps(mesh))
        command = [str(args.binary.resolve()),
                   f"--workload-configuration={directory.resolve()}/workload",
                   f"--system-configuration={HERE}/configs/system.json",
                   f"--remote-memory-configuration={HERE}/configs/remote_memory.json",
                   f"--network-configuration={directory.resolve()}/mesh.json",
                   f"--result-file={directory.resolve()}/result.json",
                   f"--logging-folder={directory.resolve()}/log"]
        if activity:
            command.append(f"--activity-file={directory.resolve()}/activity.json")
        process = subprocess.run(command, text=True, capture_output=True, timeout=90)
        (directory / "stdout.txt").write_text(process.stdout)
        (directory / "stderr.txt").write_text(process.stderr)
        if failure:
            assert process.returncode != 0, f"{name} must reject invalid input"
            return None
        if process.returncode:
            raise RuntimeError(f"{name} failed ({process.returncode}): {process.stderr[-3000:]}")
        result = json.loads((directory / "result.json").read_text())
        results[name] = result
        if activity:
            detail = json.loads((directory / "activity.json").read_text())
            assert detail["schema_version"] == 1 and detail["time_unit"] == "ns"
            assert detail["makespan_ns"] == result["makespan_ns"]
            assert len(detail["nodes"]) == sum(len(nodes) for nodes in traces)
            assert max(node["end_ns"] for node in detail["nodes"]) == result["makespan_ns"]
            assert sum(link["bytes"] for link in detail["links"]) == result["mesh_link_bytes"]
            for link in detail["links"]:
                assert link["enqueue_ns"] <= link["start_ns"] <= link["serialization_end_ns"] <= link["arrival_ns"]
                assert link["serialization_end_ns"] - link["start_ns"] == int(link["ideal_serialization_ns"])
                assert link["arrival_ns"] - link["start_ns"] == int(link["ideal_serialization_ns"] + link["ideal_latency_ns"])
            activities[name] = detail
        return result

    precise = run("nanoseconds", [[compute(Node, 1, 125 + rank),
                                   compute(Node, 2, 375, [1])] for rank in range(4)], activity=True)
    assert [r["finish_ns"] for r in precise["ranks"]] == [500, 501, 502, 503]
    assert precise["mesh_link_bytes"] == 0
    assert activities["nanoseconds"]["links"] == []
    assert all(rank["overlap_ns"] == rank["communication_busy_ns"] == rank["idle_ns"] == 0
               for rank in precise["ranks"])

    # Exceed Chakra's global 16384-node cache and require each dependency to resolve.
    cached = run("cache_eviction", [[compute(Node, i + 1, 1, [i] if i else [])
                                     for i in range(17000)]], activity=True)
    assert cached["makespan_ns"] == 17000

    for label, kind, size, expected_sent in [("allreduce", 0, 4096, 24576),
                                             ("allgather", 2, 1024, 12288),
                                             ("reducescatter", 7, 4096, 12288)]:
        traces = [[collective(Node, 1, kind, size)] for _ in range(4)]
        communication = run(label, traces, activity=True)
        assert communication["sent_bytes"] == expected_sent, (label, communication)
        # Row-major ring 0->1->2->3->0 traverses 1+2+1+2 mesh links.
        assert communication["mesh_link_bytes"] == expected_sent * 3 // 2

    traces = [[compute(Node, 1, 125), collective(Node, 2, 0, 4096, [1]),
               compute(Node, 3, 375, [2])] for _ in range(4)]
    chain = run("compute_comm_compute", traces)
    assert chain["makespan_ns"] == results["allreduce"]["makespan_ns"] + 500
    detailed_chain = run("compute_comm_compute_activity", traces, activity=True)
    assert detailed_chain == chain, "Enabling diagnostics must not change simulation results"
    for rank in detailed_chain["ranks"]:
        assert rank["compute_busy_ns"] == 500 and rank["overlap_ns"] == rank["idle_ns"] == 0
        assert rank["exposed_communication_ns"] == rank["communication_busy_ns"]
    faster = run("double_bandwidth", traces, bandwidth=100.0)
    slower = run("double_latency", traces, latency=10.0)
    assert faster["makespan_ns"] <= chain["makespan_ns"] <= slower["makespan_ns"]
    repeated = run("repeat", traces)
    assert repeated["makespan_ns"] == chain["makespan_ns"]
    assert repeated["mesh_link_bytes"] == chain["mesh_link_bytes"]
    overlap = run("compute_comm_overlap", [[compute(Node, 1, 10000),
                                            collective(Node, 2, 0, 4096)] for _ in range(4)], activity=True)
    assert overlap["makespan_ns"] == max(10000, results["allreduce"]["makespan_ns"])
    for rank in overlap["ranks"]:
        assert rank["compute_busy_ns"] == 10000
        assert rank["overlap_ns"] == rank["communication_busy_ns"]
        assert rank["exposed_communication_ns"] == rank["idle_ns"] == 0

    tiny = run("padded_scalar", [[collective(Node, 1, 0, 32)] for _ in range(8)], activity=True)
    assert tiny["sent_bytes"] == 2 * 7 * 32
    assert tiny["makespan_ns"] > 0
    assert all(link["serialization_end_ns"] == link["start_ns"] and link["ideal_serialization_ns"] > 0
               for link in activities["padded_scalar"]["links"])
    run("unpadded_scalar_rejected", [[collective(Node, 1, 0, 2)] for _ in range(8)], failure=True)
    run("incomplete_graph_rejected", [[compute(Node, 1, 100), compute(Node, 2, 100, [3]),
                                       compute(Node, 3, 100, [2])]], failure=True)

    summary = {name: {key: value[key] for key in ("makespan_ns", "sent_bytes", "mesh_link_bytes")}
               for name, value in results.items()}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("Real ASTRA mesh integration checks passed")


if __name__ == "__main__":
    main()
