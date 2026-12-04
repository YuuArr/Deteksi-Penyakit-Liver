"""Command line: python -m liverml run [--out results]."""

import argparse
from pathlib import Path

from .report import write_results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="liverml", description="Liver disease classification re-implementation.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run all experiments and write tables and figures")
    run.add_argument("--out", type=Path, default=Path("results"), help="output folder (default: results)")
    args = parser.parse_args(argv)
    for p in write_results(args.out):
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
