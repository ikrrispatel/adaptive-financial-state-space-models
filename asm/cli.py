"""Research CLI; commands write explicit artifacts and never execute trades."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiment import (
    run_fred_experiment,
    run_regime_experiment,
    run_synthetic_experiment,
    write_json,
)
from .registry import ExperimentRegistry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="asm", description="Adaptive state-space research CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    experiment = subparsers.add_parser("experiment", help="run a reproducible experiment")
    experiment.add_argument("--synthetic", action="store_true")
    experiment.add_argument("--regime", action="store_true")
    experiment.add_argument(
        "--real", action="store_true", help="download and evaluate the FRED panel"
    )
    experiment.add_argument("--seed", type=int, default=7)
    experiment.add_argument("--output", type=Path, default=Path("artifacts/runs/synthetic.json"))
    experiment.add_argument("--registry", type=Path, default=None)
    experiment.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    experiment.add_argument("--manifest", type=Path, default=Path("reports/fred-manifest.json"))
    experiment.add_argument("--vintage-date", default="2025-12-31")
    registry = subparsers.add_parser("registry", help="inspect the experiment registry")
    registry.add_argument("path", type=Path)
    benchmark = subparsers.add_parser("benchmark", help="measure local model performance")
    benchmark.add_argument("--output", type=Path, default=Path("artifacts/runs/benchmark.json"))
    benchmark.add_argument("--rows", type=int, default=1000)
    benchmark.add_argument("--state-dim", type=int, default=4)
    benchmark.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args(argv)
    if args.command == "experiment":
        if sum((args.synthetic, args.regime, args.real)) != 1:
            parser.error("choose exactly one of --synthetic, --regime, or --real")
        report = (
            run_synthetic_experiment(args.seed)
            if args.synthetic
            else run_regime_experiment(args.seed)
            if args.regime
            else run_fred_experiment(args.raw_dir, args.manifest, args.vintage_date)
        )
        write_json(report, args.output)
        if args.registry is not None:
            registry = ExperimentRegistry(args.registry)
            registry.record(
                report["experiment_id"],
                {
                    "kind": report["dataset_type"],
                    "seed": args.seed,
                    "mode": "synthetic"
                    if args.synthetic
                    else "regime"
                    if args.regime
                    else "real_fred",
                },
                report,
                dataset_fingerprint=(
                    f"{report['dataset_type']}:{report['n_observations']}:{args.seed}:{args.vintage_date}"
                    if args.real
                    else f"{report['dataset_type']}:{report['n_observations']}:{args.seed}"
                ),
            )
            registry.close()
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.command == "registry":
        registry = ExperimentRegistry(args.path)
        print(json.dumps(registry.list(), indent=2, sort_keys=True))
        registry.close()
        return 0
    if args.command == "benchmark":
        from .benchmark import benchmark as run_benchmark

        report = run_benchmark(args.rows, args.state_dim, args.repeats)
        write_json(report, args.output)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    parser.error("unknown command")


if __name__ == "__main__":
    raise SystemExit(main())
