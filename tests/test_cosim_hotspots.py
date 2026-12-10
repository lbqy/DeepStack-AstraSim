import csv
import json
import math
import random

import pytest

from mosaic.cosim.hotspots import _window_rate_peak, analyze_links, write_hotspots


def activity(records=(), *, rows=2, cols=2, duration=100, bandwidth=10):
    return {"schema_version": 1, "time_unit": "ns", "makespan_ns": duration,
            "network": {"rows": rows, "cols": cols, "bandwidth_gbyteps": bandwidth,
                        "latency_ns": 10}, "nodes": [], "links": list(records)}


def transfer(src=0, dst=1, *, size=200, start=10, end=30, arrival=90, bandwidth=10):
    return {"link_src": src, "link_dst": dst, "src_rank": 0, "dst_rank": 3,
            "bytes": size, "enqueue_ns": 0, "start_ns": start,
            "serialization_end_ns": end, "arrival_ns": arrival,
            "ideal_serialization_ns": size / bandwidth, "ideal_latency_ns": 10}


def test_directed_edges_zero_load_decimal_units_and_propagation_exclusion():
    report = analyze_links(activity([
        transfer(), transfer(1, 0, size=50, start=40, end=45),
        transfer(0, 2, size=100, start=60, end=70),
    ]), window_ns=20)
    edges = {(row["src"], row["dst"]): row for row in report["links"]}
    assert len(edges) == 8
    assert edges[0, 1]["bytes"] == 200  # Physical edge, not the message's 0->3 endpoints.
    assert edges[1, 0]["bytes"] == 50
    assert edges[1, 3]["transmissions"] == 0
    assert edges[0, 1]["effective_bandwidth_gbyteps"] == 2
    assert edges[0, 1]["bandwidth_utilization"] == pytest.approx(0.2)
    assert edges[0, 1]["busy_utilization"] == pytest.approx(0.2)
    assert edges[0, 1]["normalized_utilization"] == 1
    assert edges[1, 0]["normalized_utilization"] == 0.25
    assert edges[0, 2]["normalized_utilization"] == 0.5
    assert report["summary"]["total_link_bytes"] == 350
    assert report["summary"]["max_bandwidth_links"] == [{"src": 0, "dst": 1}]


def test_subnanosecond_messages_remain_visible_and_rounding_is_explicit():
    report = analyze_links(activity([transfer(size=2, start=10, end=10)]), window_ns=10)
    edge = next(row for row in report["links"] if (row["src"], row["dst"]) == (0, 1))
    assert edge["bandwidth_utilization"] == pytest.approx(0.002)
    assert edge["normalized_utilization"] == 1
    assert edge["busy_utilization"] == edge["window_peak_busy_utilization"] == 0
    assert edge["serialization_delta_ns"] == pytest.approx(-0.2)
    assert edge["window_peak_bandwidth_gbyteps"] == pytest.approx(0.2)
    assert edge["window_peak_bandwidth_utilization"] == pytest.approx(0.02)
    assert (edge["bandwidth_peak_window_start_ns"], edge["bandwidth_peak_window_end_ns"]) == (10, 20)


def test_window_bandwidth_spreads_bytes_and_preserves_quantization_over_nominal():
    records = [transfer(size=300, start=5, end=15, arrival=15),
               transfer(size=100, start=5, end=5, arrival=5)]
    report = analyze_links(activity(records, duration=20), window_ns=10)
    edge = report["links"][0]
    assert edge["window_peak_bandwidth_gbyteps"] == 25  # (150 distributed + 100 point bytes) / 10 ns.
    assert edge["window_peak_bandwidth_utilization"] == 2.5
    assert edge["window_peak_busy_utilization"] == 0.5
    assert edge["bandwidth_peak_window_start_ns"] == 0
    assert report["summary"]["max_window_peak_bandwidth_gbyteps"] == 25


def test_zero_duration_bytes_at_makespan_use_the_last_real_window():
    report = analyze_links(activity([transfer(size=2, start=100, end=100, arrival=100)]), window_ns=10)
    edge = report["links"][0]
    assert edge["window_peak_bandwidth_gbyteps"] == pytest.approx(0.2)
    assert (edge["bandwidth_peak_window_start_ns"], edge["bandwidth_peak_window_end_ns"]) == (90, 100)


def test_fractional_exact_end_does_not_create_an_empty_final_window():
    duration, window = 3 * 0.1, 0.1
    peak, start, end = _window_rate_peak([(duration, duration, 2)], duration, window)
    assert peak == pytest.approx(20)
    assert (start, end) == pytest.approx((0.2, duration))
    assert _window_rate_peak([(0, duration, duration)], duration, window)[0] == 1


def test_random_fractional_windows_match_brute_force_overlap_integration():
    random_source = random.Random(17)
    for _ in range(150):
        window = random_source.choice([0.01, 0.1, 0.3, 0.7, 1.25, 3.125])
        duration = random_source.choice([window * random_source.randint(1, 50),
                                         random_source.uniform(window, 40 * window)])
        points = sorted([0.0, duration] + [random_source.uniform(0, duration) for _ in range(14)])
        intervals = [(points[index], points[index + 1], random_source.randint(1, 1000))
                     for index in range(0, len(points), 2)]
        # Point transfers sit at serialization boundaries, never within a busy interval.
        transfers = intervals + [(0.0, 0.0, 7), (duration, duration, 11)]
        windows = [(index * window, min((index + 1) * window, duration))
                   for index in range(math.ceil(duration / window) + 1)
                   if index * window < duration]
        for weighted in (transfers, [(start, end, end - start) for start, end, _ in intervals]):
            reference = []
            for left, right in windows:
                amounts = []
                for start, end, amount in weighted:
                    if start == end:
                        overlap = left <= start < right or start == duration == right
                        amounts.append(amount if overlap else 0)
                    else:
                        amounts.append(amount * max(0.0, min(end, right) - max(start, left)) / (end - start))
                reference.append(math.fsum(amounts) / (right - left))
            expected = max(reference)
            actual, start, end = _window_rate_peak(weighted, duration, window)
            assert actual == pytest.approx(expected, rel=1e-12)
            assert 0 <= start < end <= duration


def test_fixed_windows_are_aligned_and_last_window_is_truncated():
    events = [transfer(size=100, start=5, end=15, arrival=15),
              transfer(size=100, start=20, end=30, arrival=30),
              transfer(size=50, start=30, end=35, arrival=35)]
    edge = analyze_links(activity(events, duration=35), window_ns=10)["links"][0]
    assert edge["window_peak_busy_utilization"] == 1
    assert (edge["peak_window_start_ns"], edge["peak_window_end_ns"]) == (20, 30)
    edge = analyze_links(activity([transfer(size=30, start=32, end=35, arrival=35)],
                                  duration=35), window_ns=10)["links"][0]
    assert edge["window_peak_busy_utilization"] == pytest.approx(0.6)
    assert (edge["peak_window_start_ns"], edge["peak_window_end_ns"]) == (30, 35)


def test_long_busy_interval_does_not_require_enumerating_every_window():
    duration = 10**12
    edge = analyze_links(activity([transfer(size=10 * duration, start=0, end=duration,
                                           arrival=duration)], duration=duration))["links"][0]
    assert edge["window_peak_busy_utilization"] == 1
    assert edge["peak_window_start_ns"] == 0
    assert edge["window_peak_bandwidth_gbyteps"] == 10


@pytest.mark.parametrize("rows,cols,duration", [(2, 2, 0), (1, 1, 100)])
def test_empty_communication_is_finite_and_keeps_physical_edges(rows, cols, duration):
    report = analyze_links(activity(rows=rows, cols=cols, duration=duration))
    assert len(report["links"]) == 2 * (rows * (cols - 1) + cols * (rows - 1))
    assert report["summary"]["max_bandwidth_utilization"] == 0
    assert report["summary"]["max_bandwidth_links"] == []
    assert all(row["normalized_utilization"] == 0 for row in report["links"])
    json.dumps(report, allow_nan=False)


def test_invalid_physical_edge_and_overlapping_busy_times_are_rejected():
    with pytest.raises(ValueError, match="mesh adjacency"):
        analyze_links(activity([transfer(0, 3)]))
    with pytest.raises(ValueError, match="Overlapping"):
        analyze_links(activity([transfer(), transfer(start=20, end=40)]))
    with pytest.raises(ValueError, match="Window duration"):
        analyze_links(activity(), window_ns=0)


@pytest.mark.parametrize("records,rows,cols", [([transfer(), transfer(1, 0, size=40, start=40, end=44)], 2, 2),
                                              ([], 1, 1)])
def test_png_csv_json_artifacts_are_consistent(tmp_path, records, rows, cols):
    from PIL import Image

    report = write_hotspots(activity(records, rows=rows, cols=cols), tmp_path, window_ns=25)
    decoded = json.loads((tmp_path / "link_hotspots.json").read_text())
    assert decoded == report
    with (tmp_path / "link_hotspots.csv").open(newline="") as file:
        table = list(csv.DictReader(file))
    assert len(table) == len(report["links"])
    assert sum(int(row["bytes"]) for row in table) == report["summary"]["total_link_bytes"]
    with Image.open(tmp_path / "link_hotspots.png") as picture:
        assert picture.format == "PNG"
        assert picture.width >= 1200 and picture.height >= 800
        assert picture.convert("RGB").getextrema() != ((255, 255),) * 3
