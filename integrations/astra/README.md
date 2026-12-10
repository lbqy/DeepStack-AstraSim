# ASTRA-sim mesh integration

This target links the real ASTRA-sim scheduler/collectives and its congestion-aware
analytical event/link engine. `MeshTopology` supplies a rectangular physical
mesh: rank = row * cols + col, route rows before columns, no wraparound,
independent full-duplex links. Each link queues complete chunks FIFO and forwards
them after serialization plus latency. It is not a cycle-accurate router model.

ASTRA's collective topology is a separate one-dimensional ring over all ranks.
The supplied configuration uses four dataset splits. The exporter must pad
AllReduce/ReduceScatter input to a multiple of `4 * ranks`, and AllGather
per-rank input to a multiple of four bytes. Logical and padded bytes must remain
separate in experiment results. The runner rejects unaligned/zero sizes.

## Build on Ubuntu 22.04 / WSL2

Install GCC/G++, CMake >= 3.22, Git, `protobuf-compiler` and `libprotobuf-dev`.
The validated C++ Protobuf version is 3.12.4 (Ubuntu's package); its generated
C++ files must be linked with the matching library. Python trace tests use
`protobuf==4.25.8` with a descriptor set, not the old protoc-generated Python.

```bash
bash integrations/astra/build.sh
python integrations/astra/test_backend.py
bash integrations/astra/run_upstream_baseline.sh
```

The build downloads sources into `.cache/astra-source` and fixes ASTRA to
`4ce9ecfe746a3ee5fe47559a11d91644d641fa7f`. It initializes only the five needed
submodules at the revisions in that commit. `ASTRA_UPSTREAM` may select a local
reference checkout as the read-only clone source; patches are always applied
inside the project cache, never to that reference. `BUILD_JOBS` defaults to four.

`patch_upstream.py` applies exact-source, idempotent changes to the cache:

- Allow subclassing the network API to record rank completion and traffic.
- Replay the optional `duration_ns` attribute exactly; standard Chakra
  `duration_micros` remains the fallback for ordinary traces.
- Reject unsupported groups/collectives and unpadded buffers before ASTRA's
  implicit short-message padding or integer division can change their meaning.

Source packages and native libraries stay in ignored cache/build directories;
only this integration and its patch definitions belong in version control.

## Runner interface

```bash
integrations/astra/build/bin/deepstack_astra_mesh \
  --workload-configuration=results/run/workload \
  --system-configuration=integrations/astra/configs/system.json \
  --remote-memory-configuration=integrations/astra/configs/remote_memory.json \
  --network-configuration=integrations/astra/configs/mesh_2x2.json \
  --result-file=results/run/astra_result.json \
  --logging-folder=results/run/log
```

There must be one `workload.<rank>.et` file per rank, each with Chakra metadata
followed by protobuf nodes encoded with varint length prefixes. `COMP_NODE`
uses `is_cpu_op=false` and unsigned `duration_ns`. `COMM_COLL_NODE` uses
`comm_type` and unsigned `comm_size` (bytes); an omitted `pg_name` means all
ranks. Data dependencies reference IDs within the same rank's file. Do not
enable `replay-only` or roofline when replaying DeepStack compute/memory costs.

The mesh JSON has `rows`, `cols`, `bandwidth_gbyteps` (decimal GB/s per direction)
and `latency_ns` (per hop). Result JSON contains global `makespan_ns`,
`sent_bytes`, `mesh_link_bytes`, and per-rank completion/compute/exposed
communication times and traffic. `sent_bytes` counts network API sends;
`mesh_link_bytes` counts each send once per physical hop, including all
collective phases/chunks. End-to-end time is the maximum rank completion time,
not the final housekeeping event in the event queue.
The pinned analytical library interprets its "GB/s" parameter as GiB/s;
the mesh adapter explicitly converts the public decimal value at that boundary.

The independent C++ test checks fixed row-first paths, all-pair Manhattan
distances, one/multiple hops, FIFO contention, duplex and disjoint paths.
The Python test launches real subprocess simulations for nanosecond timing,
cache eviction, all three collectives, compute/communication dependencies,
bandwidth/latency sensitivity, determinism and padded tiny scalars. Artifacts
are written under `results/astra_backend_tests`; the upstream example uses
`results/astra_upstream_baseline`.
