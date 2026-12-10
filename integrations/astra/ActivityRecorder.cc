// SPDX-License-Identifier: Apache-2.0
#include "ActivityRecorder.hh"
#include <stdexcept>

using namespace NetworkAnalyticalCongestionAware;

ActivityRecorder::ActivityRecorder(const std::string& path, const nlohmann::json& network) {
    if (path.empty()) {
        return;
    }
    stream_.exceptions(std::ios::badbit | std::ios::failbit);
    stream_.open(path);
    stream_ << "{\"schema_version\":1,\"time_unit\":\"ns\",\"network\":"
            << network.dump() << ",\"links\":[\n";
    Link::set_activity_observer([this](const LinkActivity& event) { record_link(event); });
}

void ActivityRecorder::record_link(const LinkActivity& event) {
    nlohmann::json item = {{"link_src", event.link_src}, {"link_dst", event.link_dst},
                           {"src_rank", event.src_rank}, {"dst_rank", event.dst_rank},
                           {"bytes", event.bytes}, {"enqueue_ns", event.enqueue_ns},
                           {"start_ns", event.start_ns},
                           {"serialization_end_ns", event.serialization_end_ns},
                           {"arrival_ns", event.arrival_ns},
                           {"ideal_serialization_ns", event.ideal_serialization_ns},
                           {"ideal_latency_ns", event.ideal_latency_ns}};
    if (!first_link_) {
        stream_ << ",\n";
    }
    stream_ << item.dump();
    first_link_ = false;
    link_bytes_ += event.bytes;
}

void ActivityRecorder::begin_nodes() {
    if (enabled()) {
        stream_ << "\n],\"nodes\":[\n";
    }
}

void ActivityRecorder::record_node(const nlohmann::json& node) {
    if (!first_node_) {
        stream_ << ",\n";
    }
    stream_ << node.dump();
    first_node_ = false;
}

void ActivityRecorder::finish(uint64_t makespan_ns, uint64_t expected_link_bytes) {
    if (!enabled()) {
        return;
    }
    Link::set_activity_observer({});
    if (link_bytes_ != expected_link_bytes) {
        throw std::runtime_error("Per-link activity bytes do not match network API traffic");
    }
    stream_ << "\n],\"makespan_ns\":" << makespan_ns << "}\n";
    stream_.close();
}

ActivityRecorder::~ActivityRecorder() {
    if (enabled()) {
        Link::set_activity_observer({});
    }
}
