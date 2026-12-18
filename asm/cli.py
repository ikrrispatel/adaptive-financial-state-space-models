"""Research CLI; commands write explicit artifacts and never execute trades."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiment import run_regime_experiment, run_synthetic_experiment, write_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="asm", description="Adaptive state-space research CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    experiment = subparsers.add_parser("experiment", help="run a reproducible experiment")
    experiment.add_argument("--synthetic", action="store_true")
    experiment.add_argument("--regime", action="store_true")
    experiment.add_argument("--seed", type=int, default=7)
    experiment.add_argument("--output", type=Path, default=Path("artifacts/runs/synthetic.json"))
    args = parser.parse_args(argv)
    if args.command == "experiment":
        if args.synthetic == args.regime:
            parser.error("choose exactly one of --synthetic or --regime")
        report = run_synthetic_experiment(args.seed) if args.synthetic else run_regime_experiment(args.seed)
        write_json(report, args.output)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    parser.error("unknown command")


if __name__ == "__main__":
    raise SystemExit(main())
