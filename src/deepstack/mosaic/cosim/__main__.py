import argparse
import json
from pathlib import Path

from .run import run


def main():
    parser = argparse.ArgumentParser(description="Run DeepStack dense decode on an ASTRA-sim die mesh")
    command = parser.add_subparsers(dest="command", required=True).add_parser("run")
    command.add_argument("--config", type=Path, required=True, help="JSON experiment configuration")
    command.add_argument("--output", type=Path, required=True, help="empty result directory")
    command.add_argument("--binary", type=Path, help="ASTRA mesh executable (default: ASTRA_MESH_BIN or local build)")
    command.add_argument("--overlap", choices=("none", "waves"), help="override the compute/communication schedule")
    command.add_argument("--perfetto", action="store_true", help="export the simulated timeline to perfetto.json.gz")
    command.add_argument("--hotspots", action="store_true", help="plot directed mesh utilization and export link metrics")
    command.add_argument("--hotspot-window-ns", type=float, default=1000,
                         help="window for measuring peak link utilization in ns (default: 1000)")
    args = parser.parse_args()
    values = json.loads(args.config.read_text(encoding="utf-8"))
    if args.overlap:
        values["overlap"] = args.overlap
    row = run(values, args.output, args.binary, perfetto=args.perfetto,
              hotspots=args.hotspots, window_ns=args.hotspot_window_ns)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
