// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <astra-network-analytical/congestion_aware/Topology.h>

// Physical mesh routing is independent of ASTRA's one-dimensional ring collective.
class MeshTopology final : public NetworkAnalyticalCongestionAware::Topology {
  public:
    MeshTopology(int rows, int cols, double bandwidth_gbyteps, double latency_ns);
    NetworkAnalyticalCongestionAware::Route route(
        NetworkAnalytical::DeviceId src,
        NetworkAnalytical::DeviceId dst) const noexcept override;

  private:
    int rows_;
    int cols_;
};
