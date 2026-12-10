// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <astra-network-analytical/congestion_aware/Link.h>
#include <json/json.hpp>
#include <fstream>
#include <string>

// Stream link records as events execute; retain no unbounded activity vector.
class ActivityRecorder {
  public:
    ActivityRecorder(const std::string& path, const nlohmann::json& network);
    bool enabled() const { return stream_.is_open(); }
    void record_link(const NetworkAnalyticalCongestionAware::LinkActivity& event);
    void begin_nodes();
    void record_node(const nlohmann::json& node);
    void finish(uint64_t makespan_ns, uint64_t expected_link_bytes);
    ~ActivityRecorder();

  private:
    std::ofstream stream_;
    uint64_t link_bytes_ = 0;
    bool first_link_ = true;
    bool first_node_ = true;
};
