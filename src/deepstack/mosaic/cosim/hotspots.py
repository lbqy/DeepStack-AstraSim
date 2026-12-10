"""Directed mesh traffic, serialization occupancy, and fixed-window hotspots.

The color metric is delivered bytes / (rated bytes/ns * simulation makespan).
It includes compute/idle time in the denominator. Serialization occupancy is
reported separately: ASTRA floors serialization durations to nanoseconds, so
short messages can carry bytes while contributing no simulated busy time.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


def _edges(rows, cols):
    for src in range(rows * cols):
        row, col = divmod(src, cols)
        for dr, dc in ((-1, 0), (0, -1), (0, 1), (1, 0)):
            if 0 <= row + dr < rows and 0 <= col + dc < cols:
                yield src, (row + dr) * cols + col + dc


def _window_index(timestamp, window, *, before=False):
    # Division can round to the wrong side of a fractional window boundary.
    index = math.floor(timestamp / window)
    if timestamp < index * window:
        index -= 1
    elif timestamp >= (index + 1) * window:
        index += 1
    if before and timestamp == index * window:
        index -= 1
    return index


def _window_rate_peak(transfers, duration, window):
    """Peak amount/ns, distributing each amount uniformly over its interval.

    Only interval boundaries need accumulating. An interior full window has
    its transfer's rate, because positive serialization intervals cannot
    overlap. This keeps work proportional to transfers rather than makespan.
    """
    boundary_amount = {}
    full_peak = (0.0, 0)
    for start, end, amount in transfers:
        if not amount:
            continue
        if start == end:
            index = min(_window_index(start, window), _window_index(duration, window, before=True))
            boundary_amount[index] = boundary_amount.get(index, 0.0) + amount
            continue
        rate = amount / (end - start)
        first = _window_index(start, window)
        last = _window_index(end, window, before=True)
        if first == last:
            boundary_amount[first] = boundary_amount.get(first, 0.0) + amount
        else:
            boundary_amount[first] = (boundary_amount.get(first, 0.0)
                                      + rate * ((first + 1) * window - start))
            boundary_amount[last] = boundary_amount.get(last, 0.0) + rate * (end - last * window)
            if last > first + 1 and (rate, -(first + 1)) > (full_peak[0], -full_peak[1]):
                full_peak = rate, first + 1
    candidates = [(amount / (min((index + 1) * window, duration) - index * window), index)
                  for index, amount in boundary_amount.items()]
    candidates.append(full_peak)
    peak, index = max(candidates, key=lambda item: (item[0], -item[1]))
    return peak, index * window, min((index + 1) * window, duration)


def analyze_links(activity, *, window_ns=1000.0):
    """Aggregate schema-v1 ASTRA activity, including both directions of idle edges.

    Fixed windows start at time zero. The final window is truncated at the
    makespan and uses its actual duration. Busy intervals exclude propagation
    and queueing. Positive serialization intervals on a directed edge must not
    overlap, as required by the backend's single-link serialization resource.
    """
    if activity["schema_version"] != 1 or activity["time_unit"] != "ns":
        raise ValueError("Expected ASTRA activity schema 1 with nanosecond timestamps")
    network = activity["network"]
    rows, cols = network["rows"], network["cols"]
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
           for value in (rows, cols)):
        raise ValueError("Mesh rows and columns must be positive integers")
    bandwidth = float(network["bandwidth_gbyteps"])
    duration = float(activity["makespan_ns"])
    window = float(window_ns)
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Link bandwidth must be positive and finite")
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("Makespan must be nonnegative and finite")
    if not math.isfinite(window) or window <= 0:
        raise ValueError("Window duration must be positive and finite")

    grouped = {edge: [] for edge in _edges(rows, cols)}
    for record in activity["links"]:
        edge = record["link_src"], record["link_dst"]
        if edge not in grouped:
            raise ValueError(f"Activity edge {edge} is not a directed mesh adjacency")
        size = record["bytes"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError("Link bytes must be a nonnegative integer")
        times = [float(record[key]) for key in
                 ("enqueue_ns", "start_ns", "serialization_end_ns", "arrival_ns")]
        if not all(math.isfinite(value) for value in times) or not (
                0 <= times[0] <= times[1] <= times[2] <= times[3] <= duration):
            raise ValueError(f"Invalid activity timestamps on edge {edge}")
        ideal = float(record["ideal_serialization_ns"])
        if not math.isfinite(ideal) or ideal < 0:
            raise ValueError("Ideal serialization duration must be nonnegative and finite")
        if size and duration == 0:
            raise ValueError("Nonzero link bytes require a positive makespan")
        grouped[edge].append(record)

    links = []
    for (src, dst), records in grouped.items():
        intervals = sorted((float(row["start_ns"]), float(row["serialization_end_ns"]))
                           for row in records)
        previous_end = 0.0
        for start, end in intervals:
            if start < previous_end:
                raise ValueError(f"Overlapping serialization intervals on edge {(src, dst)}")
            previous_end = end
        size = sum(row["bytes"] for row in records)
        busy = math.fsum(end - start for start, end in intervals)
        ideal = math.fsum(float(row["ideal_serialization_ns"]) for row in records)
        effective = size / duration if duration else 0.0  # bytes/ns == decimal GB/s.
        peak, peak_start, peak_end = _window_rate_peak(
            [(start, end, end - start) for start, end in intervals], duration, window)
        byte_peak, byte_peak_start, byte_peak_end = _window_rate_peak(
            [(float(row["start_ns"]), float(row["serialization_end_ns"]), row["bytes"])
             for row in records], duration, window)
        links.append({
            "src": src, "dst": dst,
            "src_row": src // cols, "src_col": src % cols,
            "dst_row": dst // cols, "dst_col": dst % cols,
            "transmissions": len(records), "bytes": size,
            "effective_bandwidth_gbyteps": effective,
            "bandwidth_utilization": effective / bandwidth,
            "busy_utilization": busy / duration if duration else 0.0,
            "serialization_ns": busy, "ideal_serialization_ns": ideal,
            "serialization_delta_ns": busy - ideal,
            "window_peak_busy_utilization": peak,
            "peak_window_start_ns": peak_start, "peak_window_end_ns": peak_end,
            "window_peak_bandwidth_gbyteps": byte_peak,
            "window_peak_bandwidth_utilization": byte_peak / bandwidth,
            "bandwidth_peak_window_start_ns": byte_peak_start,
            "bandwidth_peak_window_end_ns": byte_peak_end,
        })
    maximum = max((row["bandwidth_utilization"] for row in links), default=0.0)
    for row in links:
        row["normalized_utilization"] = row["bandwidth_utilization"] / maximum if maximum else 0.0

    def hottest(field):
        value = max((row[field] for row in links), default=0.0)
        selected = [{"src": row["src"], "dst": row["dst"]} for row in links
                    if value and row[field] == value]
        return value, selected

    max_busy, busy_links = hottest("busy_utilization")
    max_peak, peak_links = hottest("window_peak_busy_utilization")
    max_byte_peak, byte_peak_links = hottest("window_peak_bandwidth_utilization")
    _, bandwidth_links = hottest("bandwidth_utilization")
    summary = {
        "directed_link_count": len(links),
        "transmission_count": sum(row["transmissions"] for row in links),
        "total_link_bytes": sum(row["bytes"] for row in links),
        "max_bandwidth_utilization": maximum,
        "max_effective_bandwidth_gbyteps": maximum * bandwidth,
        "max_bandwidth_links": bandwidth_links,
        "max_busy_utilization": max_busy, "max_busy_links": busy_links,
        "max_window_peak_busy_utilization": max_peak,
        "max_window_peak_busy_links": peak_links,
        "max_window_peak_bandwidth_utilization": max_byte_peak,
        "max_window_peak_bandwidth_gbyteps": max_byte_peak * bandwidth,
        "max_window_peak_bandwidth_links": byte_peak_links,
        "serialization_delta_ns": math.fsum(row["serialization_delta_ns"] for row in links),
    }
    return {
        "schema_version": 1, "network": dict(network), "makespan_ns": duration,
        "window_ns": window,
        "definitions": {
            "bandwidth_utilization": "link bytes / (makespan_ns * rated decimal GB/s)",
            "normalized_utilization": "bandwidth_utilization / maximum across this run; zero for no traffic",
            "busy_utilization": "sum(serialization_end_ns - start_ns) / makespan_ns",
            "window_peak_busy_utilization": "max serialized busy time / window duration; origin 0, final window truncated",
            "window_peak_bandwidth_utilization": "max allocated bytes / (window duration * rated decimal GB/s); bytes spread over serialization, zero-duration bytes in start bin, makespan boundary in last bin; tick rounding can exceed rated bandwidth",
            "serialization_delta_ns": "simulated serialization minus ideal serialization; includes nanosecond rounding",
        },
        "summary": summary, "links": links,
    }


def _plot(report, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.cm import ScalarMappable

    network, summary = report["network"], report["summary"]
    rows, cols = network["rows"], network["cols"]
    figure = Figure(figsize=(max(7.4, cols * 2.0 + 2), max(4.8, rows * 1.9 + 2)))
    FigureCanvasAgg(figure)
    axis = figure.add_axes((0.06, 0.22, 0.76, 0.52))
    cmap = LinearSegmentedColormap.from_list(
        "mesh_load", ["#d9e1e8", "#87bcbd", "#e5c56b", "#d87345", "#b63b3f"])
    for row in report["links"]:
        start = row["src_col"], -row["src_row"]
        end = row["dst_col"], -row["dst_row"]
        color = cmap(row["normalized_utilization"])
        axis.add_patch(FancyArrowPatch(
            start, end, connectionstyle="arc3,rad=0.16", arrowstyle="-|>",
            mutation_scale=13, shrinkA=21, shrinkB=21, linewidth=2.8, color=color))
        dx, dy = end[0] - start[0], end[1] - start[1]
        label_x = (start[0] + end[0]) / 2 + dy * 0.18
        label_y = (start[1] + end[1]) / 2 - dx * 0.18
        axis.text(label_x, label_y, f"{100 * row['bandwidth_utilization']:.3g}%",
                  ha="center", va="center", fontsize=9, color="#344054",
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.1})
    for rank in range(rows * cols):
        y, x = divmod(rank, cols)
        axis.scatter([x], [-y], s=850, color="white", edgecolors="#475467", linewidths=1.5, zorder=3)
        axis.text(x, -y, str(rank), ha="center", va="center", fontsize=12,
                  color="#1d2939", fontweight="bold", zorder=4)
    axis.set_xlim(-0.55, cols - 0.45)
    axis.set_ylim(-rows + 0.45, 0.55)
    axis.set_aspect("equal")
    axis.axis("off")
    color_axis = figure.add_axes((0.88, 0.29, 0.025, 0.39))
    colorbar = figure.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=color_axis)
    colorbar.set_label("Relative average bandwidth utilization", fontsize=9, labelpad=10)
    colorbar.ax.tick_params(labelsize=9)
    figure.text(0.06, 0.94, f"{rows} x {cols} mesh | directed link hotspots",
                fontsize=17, fontweight="bold", color="#101828")
    hottest = summary["max_bandwidth_links"]
    where = ", ".join(f"{edge['src']}->{edge['dst']}" for edge in hottest[:4])
    if len(hottest) > 4:
        where += f" (+{len(hottest) - 4} tied links)"
    if not hottest:
        where = "no mesh traffic"
    figure.text(0.06, 0.875,
                f"Maximum average: {100 * summary['max_bandwidth_utilization']:.4g}% of rated bandwidth"
                f" | {summary['max_effective_bandwidth_gbyteps']:.4g} GB/s | {where}", fontsize=10.5)
    figure.text(0.06, 0.825,
                f"Window peak bandwidth: {100 * summary['max_window_peak_bandwidth_utilization']:.4g}% of rated"
                f" | {summary['max_window_peak_bandwidth_gbyteps']:.4g} GB/s"
                f" | fixed {report['window_ns']:g} ns windows", fontsize=10)
    figure.text(0.06, 0.78,
                f"Peak serialization busy fraction: {100 * summary['max_window_peak_busy_utilization']:.4g}%"
                " | same windows, aligned at t=0", fontsize=10)
    figure.text(0.06, 0.115,
                f"Arrows: physical direction. Labels: whole-run average bytes / rated capacity."
                f"\nColors: divided by this run's maximum; grey = zero traffic. Makespan: {report['makespan_ns']:g} ns.",
                fontsize=9, color="#475467", linespacing=1.5)
    figure.text(0.06, 0.045,
                "Busy time excludes propagation/queueing; the final window uses its remaining duration."
                "\nTick rounding may exceed rated bandwidth; zero-duration transfers enter their start window.",
                fontsize=8.5, color="#667085", linespacing=1.4)
    figure.savefig(path, dpi=180, facecolor="white")


def write_hotspots(activity, output_dir, *, window_ns=1000.0):
    """Write link_hotspots.png/.csv/.json and return the complete metrics report."""
    report = analyze_links(activity, window_ns=window_ns)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "link_hotspots.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    columns = ["src", "dst", "src_row", "src_col", "dst_row", "dst_col", "transmissions", "bytes",
               "effective_bandwidth_gbyteps", "bandwidth_utilization", "normalized_utilization",
               "busy_utilization", "serialization_ns", "ideal_serialization_ns", "serialization_delta_ns",
               "window_peak_busy_utilization", "peak_window_start_ns", "peak_window_end_ns",
               "window_peak_bandwidth_gbyteps", "window_peak_bandwidth_utilization",
               "bandwidth_peak_window_start_ns", "bandwidth_peak_window_end_ns"]
    with (output / "link_hotspots.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(report["links"])
    _plot(report, output / "link_hotspots.png")
    return report
