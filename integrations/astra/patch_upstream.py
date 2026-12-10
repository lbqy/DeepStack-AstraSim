# SPDX-License-Identifier: MIT
# Patch snippets derive from ASTRA-sim/Chakra; see LICENSE.astra-sim.
"""Apply the small, version-checked compatibility changes to the cached source."""
from pathlib import Path
import argparse
import subprocess
from patch_activity import patch_activity

COMMIT = "4ce9ecfe746a3ee5fe47559a11d91644d641fa7f"


def patch(path: Path, before: str, after: str) -> None:
    text = path.read_text()
    if after in text:
        return
    if text.count(before) != 1:
        raise RuntimeError(f"Unexpected source while patching {path}")
    path.write_text(text.replace(before, after))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    source = parser.parse_args().source.resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != COMMIT:
        raise RuntimeError(f"Expected ASTRA {COMMIT}, got {revision}")
    patch(source / "astra-sim/network_frontend/analytical/include/congestion_aware/CongestionAwareNetworkApi.hh",
          "class CongestionAwareNetworkApi final : public CommonNetworkApi",
          "class CongestionAwareNetworkApi : public CommonNetworkApi")
    patch(source / "astra-sim/workload/Workload.cc", """    if (node->runtime() != 0ul) {
        // chakra runtimes are in microseconds and we should convert it into
        // nanoseconds
        runtime = node->runtime() * 1000;
    }
    if (node->is_cpu_op()) {""", """    if (node->has_attr("duration_ns")) {
        runtime = node->get_attr<uint64_t>("duration_ns");
    } else if (node->runtime() != 0ul) {
        // Standard Chakra traces retain their microsecond semantics.
        runtime = node->runtime() * 1000;
    }
    if (node->is_cpu_op()) {""")
    patch(source / "astra-sim/workload/Workload.cc", """    const auto comm_size = node->comm_size<uint64_t>();
    // Record communication size for bandwidth calculation""", """    const auto comm_size = node->comm_size<uint64_t>();
    // This integration uses full-group rings and exactly four dataset splits.
    if (comm_group != nullptr) {
        throw std::runtime_error("Mesh integration currently requires full-group collectives");
    }
    uint64_t alignment = 4;
    if (comm_type == ChakraCollectiveCommType::ALL_REDUCE ||
        comm_type == ChakraCollectiveCommType::REDUCE_SCATTER) {
        alignment *= sys->total_nodes;
    } else if (comm_type != ChakraCollectiveCommType::ALL_GATHER) {
        throw std::runtime_error("Mesh integration supports AllReduce, AllGather and ReduceScatter");
    }
    if (comm_size == 0 || comm_size % alignment != 0) {
        throw std::runtime_error("Collective comm_size must be positive and padded for ring/four chunks");
    }
    // Record communication size for bandwidth calculation""")
    patch_activity(source, patch)


if __name__ == "__main__":
    main()
