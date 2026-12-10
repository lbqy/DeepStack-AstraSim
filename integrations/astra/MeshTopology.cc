// SPDX-License-Identifier: Apache-2.0
#include "MeshTopology.hh"

#include <cassert>
#include <cmath>
#include <stdexcept>

using namespace NetworkAnalyticalCongestionAware;

MeshTopology::MeshTopology(int rows, int cols, double bandwidth_gbyteps,
                           double latency_ns)
    : rows_(rows), cols_(cols) {
    if (rows <= 0 || cols <= 0 || !std::isfinite(bandwidth_gbyteps) ||
        bandwidth_gbyteps <= 0 || !std::isfinite(latency_ns) || latency_ns < 0) {
        throw std::invalid_argument("Mesh dimensions/bandwidth must be positive; latency must be nonnegative");
    }
    npus_count = rows * cols;
    devices_count = npus_count;
    // Logical collective dimension; physical coordinates are held separately.
    dims_count = 1;
    npus_count_per_dim = {npus_count};
    // This pinned backend calls GiB/s "GB/s". The public mesh input uses decimal GB/s.
    const double backend_bandwidth = bandwidth_gbyteps * 1e9 / (1ULL << 30);
    bandwidth_per_dim = {backend_bandwidth};
    instantiate_devices();
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const int rank = y * cols + x;
            if (x + 1 < cols) {
                connect(rank, rank + 1, backend_bandwidth, latency_ns);
            }
            if (y + 1 < rows) {
                connect(rank, rank + cols, backend_bandwidth, latency_ns);
            }
        }
    }
}

Route MeshTopology::route(DeviceId src, DeviceId dst) const noexcept {
    assert(src >= 0 && src < npus_count && dst >= 0 && dst < npus_count);
    Route path;
    path.push_back(devices[src]);
    int x = src % cols_;
    int y = src / cols_;
    const int dst_x = dst % cols_;
    const int dst_y = dst / cols_;
    while (y != dst_y) {
        y += (y < dst_y ? 1 : -1);
        path.push_back(devices[y * cols_ + x]);
    }
    while (x != dst_x) {
        x += (x < dst_x ? 1 : -1);
        path.push_back(devices[y * cols_ + x]);
    }
    return path;
}
