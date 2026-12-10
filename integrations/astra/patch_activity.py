# SPDX-License-Identifier: MIT
# Instrumentation for the pinned analytical backend. See LICENSE.astra-sim.
"""Add an optional observer at the actual per-link scheduling boundary."""


def patch_activity(source, patch):
    backend = source / "extern/network_backend/analytical"
    headers = backend / "include/astra-network-analytical/congestion_aware"
    network = backend / "congestion_aware/network"
    patch(headers / "Chunk.h", """class Chunk {
  public:
""", """class Chunk {
  public:
    DeviceId original_source() const noexcept { return original_source_; }
    DeviceId original_destination() const noexcept { return original_destination_; }
    EventTime link_enqueue_time() const noexcept { return link_enqueue_time_; }
    void set_link_enqueue_time(EventTime time) noexcept { link_enqueue_time_ = time; }
""")
    patch(headers / "Chunk.h", """  private:
    /// size of the chunk""", """  private:
    DeviceId original_source_;
    DeviceId original_destination_;
    EventTime link_enqueue_time_ = 0;

    /// size of the chunk""")
    patch(network / "Chunk.cpp", """    assert(callback != nullptr);
}""", """    assert(callback != nullptr);
    original_source_ = this->route.front()->get_id();
    original_destination_ = this->route.back()->get_id();
}""")
    patch(headers / "Link.h", "#include <memory>", "#include <memory>\n#include <functional>")
    patch(headers / "Link.h", """class Link {
  public:
""", """struct LinkActivity {
    DeviceId link_src;
    DeviceId link_dst;
    DeviceId src_rank;
    DeviceId dst_rank;
    ChunkSize bytes;
    EventTime enqueue_ns;
    EventTime start_ns;
    EventTime serialization_end_ns;
    EventTime arrival_ns;
    double ideal_serialization_ns;
    double ideal_latency_ns;
};

class Link {
  public:
    static void set_activity_observer(std::function<void(const LinkActivity&)> observer);
""")
    patch(headers / "Link.h", """    static std::shared_ptr<EventQueue> event_queue;""", """    static std::shared_ptr<EventQueue> event_queue;
    static std::function<void(const LinkActivity&)> activity_observer;""")
    patch(network / "Link.cpp", """std::shared_ptr<EventQueue> Link::event_queue;""", """std::shared_ptr<EventQueue> Link::event_queue;
std::function<void(const LinkActivity&)> Link::activity_observer;

void Link::set_activity_observer(std::function<void(const LinkActivity&)> observer) {
    activity_observer = std::move(observer);
}""")
    patch(network / "Link.cpp", """void Link::send(std::unique_ptr<Chunk> chunk) noexcept {
    assert(chunk != nullptr);
""", """void Link::send(std::unique_ptr<Chunk> chunk) noexcept {
    assert(chunk != nullptr);
    if (activity_observer) {
        chunk->set_link_enqueue_time(event_queue->get_current_time());
    }
""")
    patch(network / "Link.cpp", """    const auto chunk_arrival_time = current_time + communication_time;
    auto* const chunk_ptr""", """    const auto chunk_arrival_time = current_time + communication_time;
    if (activity_observer) {
        activity_observer(LinkActivity{
            chunk->current_device()->get_id(), chunk->next_device()->get_id(),
            chunk->original_source(), chunk->original_destination(), chunk_size,
            chunk->link_enqueue_time(), current_time,
            current_time + serialization_delay(chunk_size), chunk_arrival_time,
            static_cast<double>(chunk_size) / bandwidth_Bpns, latency});
    }
    auto* const chunk_ptr""")
