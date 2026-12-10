// SPDX-License-Identifier: Apache-2.0
#include "TimelineStats.hh"
#include <iostream>

static void require(bool condition) {
    if (!condition) {
        throw std::runtime_error("Incorrect interval-union timeline statistics");
    }
}

int main() {
    // Initial/trailing idle and overlapping receives must not be counted as overlap.
    const auto gaps = timeline_stats({{10, 20}, {40, 50}},
                                     {{15, 25}, {18, 28}, {60, 70}}, 100);
    require(gaps.compute_busy_ns == 20 && gaps.communication_busy_ns == 23);
    require(gaps.overlap_ns == 5 && gaps.exposed_communication_ns == 18 && gaps.idle_ns == 62);
    const auto serial = timeline_stats({{0, 100}, {200, 300}}, {{100, 200}}, 300);
    require(serial.compute_busy_ns == 200 && serial.communication_busy_ns == 100);
    require(serial.overlap_ns == 0 && serial.exposed_communication_ns == 100 && serial.idle_ns == 0);
    const auto hidden = timeline_stats({{0, 100}}, {{10, 50}, {30, 75}}, 100);
    require(hidden.communication_busy_ns == 65 && hidden.overlap_ns == 65);
    require(hidden.exposed_communication_ns == 0 && hidden.idle_ns == 0);
    const auto empty = timeline_stats({}, {{1, 1}}, 0);
    require(empty.compute_busy_ns == 0 && empty.communication_busy_ns == 0 && empty.idle_ns == 0);
    std::cout << "Compute/communication interval unions, intersections and idle gaps passed\n";
}
