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
    args = parser.parse_args()
    values = json.loads(args.config.read_text(encoding="utf-8"))
    print(json.dumps(run(values, args.output, args.binary), indent=2))


if __name__ == "__main__":
    main()
