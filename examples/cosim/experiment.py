"""Run the published decode cases and one-factor network/DRAM comparisons."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mosaic.cosim.run import run, write_json


def cases():
    for model, batches in [("llama3_8b", (1,)), ("llama3_70b", (1, 64))]:
        for batch in batches:
            base = dict(model=model, batch_size=batch)
            for label, changes in [
                ("baseline", {}), ("bw50", {"bandwidth_gbyteps": 50}), ("bw200", {"bandwidth_gbyteps": 200}),
                ("hop5", {"latency_ns": 5}), ("hop20", {"latency_ns": 20}),
                ("half", {"dram": "half"}), ("full", {"dram": "full"}),
            ]:
                yield f"{model}_bs{batch}_{label}", base | changes


def plot(rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    for model, batch in sorted({(r["model"], r["batch_size"]) for r in rows}):
        group = [r for r in rows if r["model"] == model and r["batch_size"] == batch and r["status"] == "OK"]
        for ax, (key, xlabel, labels) in zip(axes, [
            ("bandwidth_gbyteps", "Link bandwidth (GB/s)", ("bw50", "baseline", "bw200")),
            ("latency_ns", "Per-hop latency (ns)", ("hop5", "baseline", "hop20")),
            ("dram", "Connected DRAM layers", ("half", "full")),
        ]):
            selected = [row for label in labels for row in group if row["case"].endswith("_" + label)]
            if selected:
                points = [v[key] for v in selected]
                group_label = f"{model.split('_')[-1].upper()} BS{batch}"
                line, = ax.plot(points, [v["latency_ms"] for v in selected], "o-",
                                label=f"{group_label} · ASTRA")
                ax.plot(points, [v["deepstack_ms"] for v in selected], "x--", color=line.get_color(),
                        label=f"{group_label} · DeepStack")
            ax.set(xlabel=xlabel, ylabel="Decode latency (ms)")
    for ax in axes:
        if ax.lines:
            ax.legend()
    fig.suptitle("Llama decode on a 2×4 die mesh · TP8 · KV 2048")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("choose an empty output directory")
    rows = []
    for name, config in cases():
        row = {"case": name, **run(config, args.output / name)}
        print(f"{name}: {row['status']}  {row['latency_ms']} ms", flush=True)
        rows.append(row)
    with (args.output / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output / "comparison.json", rows)
    plot(rows, args.output / "latency.png")


if __name__ == "__main__":
    main()
