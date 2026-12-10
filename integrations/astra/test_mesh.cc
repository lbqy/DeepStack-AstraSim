// SPDX-License-Identifier: Apache-2.0
#include "MeshTopology.hh"
#include <astra-network-analytical/congestion_aware/Chunk.h>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace NetworkAnalytical;
using namespace NetworkAnalyticalCongestionAware;

struct Arrival {
    std::shared_ptr<EventQueue> queue;
    uint64_t time = 0;
    int callbacks = 0;
};

static void arrived(void* argument) {
    auto& arrival = *static_cast<Arrival*>(argument);
    arrival.time = arrival.queue->get_current_time();
    ++arrival.callbacks;
}

static void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static void scenario(std::vector<std::pair<int, int>> flows,
                     std::vector<uint64_t> expected) {
    auto queue = std::make_shared<EventQueue>();
    Topology::set_event_queue(queue);
    MeshTopology mesh(2, 4, 50.0, 5.0);
    std::vector<Arrival> results(flows.size());
    for (size_t i = 0; i < flows.size(); ++i) {
        results[i].queue = queue;
        mesh.send(std::make_unique<Chunk>(1000, mesh.route(flows[i].first, flows[i].second),
                                          arrived, &results[i]));
    }
    while (!queue->finished()) {
        queue->proceed();
    }
    for (size_t i = 0; i < flows.size(); ++i) {
        require(results[i].callbacks == 1, "Chunk must complete exactly once");
        if (results[i].time != expected[i]) {
            throw std::runtime_error("Transfer " + std::to_string(i) + ": expected " +
                                     std::to_string(expected[i]) + " ns, got " +
                                     std::to_string(results[i].time));
        }
    }
}

int main() {
    MeshTopology mesh(3, 4, 50.0, 5.0);
    for (int src = 0; src < 12; ++src) {
        for (int dst = 0; dst < 12; ++dst) {
            auto path = mesh.route(src, dst);
            require(path.front()->get_id() == src && path.back()->get_id() == dst,
                    "Route endpoints must match");
            const int hops = std::abs(src % 4 - dst % 4) + std::abs(src / 4 - dst / 4);
            require(path.size() == static_cast<size_t>(hops + 1), "Route must have Manhattan length");
            int previous = src;
            bool started_col = false;
            for (auto it = std::next(path.begin()); it != path.end(); ++it) {
                const int next = (*it)->get_id();
                const int dx = std::abs(previous % 4 - next % 4);
                const int dy = std::abs(previous / 4 - next / 4);
                require(dx + dy == 1, "Each hop must be an adjacent mesh edge without wraparound");
                require(!(started_col && dy), "Route must finish rows before columns");
                started_col = started_col || dx;
                previous = next;
            }
        }
    }
    std::vector<int> fixed_route;
    for (auto device : mesh.route(0, 7)) {
        fixed_route.push_back(device->get_id());
    }
    require(fixed_route == std::vector<int>({0, 4, 5, 6, 7}), "Row-first fixed path mismatch");
    scenario({{0, 1}}, {25});
    scenario({{0, 3}}, {75});
    scenario({{0, 1}, {0, 1}}, {25, 45});
    scenario({{0, 1}, {1, 0}}, {25, 25});
    scenario({{0, 1}, {4, 5}}, {25, 25});
    std::cout << "Row-first mesh routes, hop latency, FIFO contention, duplex and disjoint paths passed\n";
}
