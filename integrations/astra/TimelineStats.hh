// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

using TimeIntervals = std::vector<std::pair<uint64_t, uint64_t>>;

inline TimeIntervals merge_intervals(TimeIntervals intervals) {
    std::sort(intervals.begin(), intervals.end());
    TimeIntervals merged;
    for (const auto& interval : intervals) {
        if (interval.second < interval.first) {
            throw std::invalid_argument("Timeline interval ends before its start");
        }
        if (interval.second == interval.first) {
            continue;
        }
        if (merged.empty() || interval.first > merged.back().second) {
            merged.push_back(interval);
        } else {
            merged.back().second = std::max(merged.back().second, interval.second);
        }
    }
    return merged;
}

inline uint64_t interval_duration(const TimeIntervals& merged) {
    uint64_t total = 0;
    for (const auto& interval : merged) {
        total += interval.second - interval.first;
    }
    return total;
}

struct TimelineStats {
    uint64_t compute_busy_ns;
    uint64_t communication_busy_ns;
    uint64_t overlap_ns;
    uint64_t exposed_communication_ns;
    uint64_t idle_ns;
};

inline TimelineStats timeline_stats(TimeIntervals compute, TimeIntervals communication,
                                    uint64_t finish_ns) {
    compute = merge_intervals(std::move(compute));
    communication = merge_intervals(std::move(communication));
    const uint64_t compute_busy = interval_duration(compute);
    const uint64_t communication_busy = interval_duration(communication);
    uint64_t overlap = 0;
    size_t i = 0, j = 0;
    while (i < compute.size() && j < communication.size()) {
        const auto start = std::max(compute[i].first, communication[j].first);
        const auto end = std::min(compute[i].second, communication[j].second);
        if (end > start) {
            overlap += end - start;
        }
        if (compute[i].second < communication[j].second) {
            ++i;
        } else {
            ++j;
        }
    }
    const uint64_t occupied = compute_busy + communication_busy - overlap;
    if (occupied > finish_ns) {
        throw std::runtime_error("Activity exceeds rank completion time");
    }
    return {compute_busy, communication_busy, overlap, communication_busy - overlap,
            finish_ns - occupied};
}
