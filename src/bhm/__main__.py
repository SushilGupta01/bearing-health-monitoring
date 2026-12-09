"""Command line: ``python -m bhm {extract,analyze,all,synthetic}``."""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import ALARM_PERSISTENCE, BASELINE_WINDOW, SNAPSHOT_SAMPLES


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m bhm", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("extract", help="compute the feature table from raw snapshot files")
    p.add_argument("--data", required=True, help="folder containing the extracted IMS tests")
    p.add_argument("--features", default="data/features.parquet")
    p.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPUs - 1)")

    p = sub.add_parser("analyze", help="health index, alarms, fault modes, RUL, figures and dashboard")
    p.add_argument("--features", default="data/features.parquet")
    p.add_argument("--out", default="reports")
    p.add_argument("--baseline", type=float, nargs=2, default=list(BASELINE_WINDOW),
                   metavar=("START", "END"), help="healthy window as fractions of test duration")
    p.add_argument("--persistence", type=int, default=ALARM_PERSISTENCE)
    p.add_argument("--no-diagnose", action="store_true", help="skip the envelope-spectrum check")

    p = sub.add_parser("all", help="extract then analyze")
    p.add_argument("--data", required=True)
    p.add_argument("--features", default="data/features.parquet")
    p.add_argument("--out", default="reports")
    p.add_argument("--workers", type=int, default=None)

    p = sub.add_parser("synthetic", help="write IMS-format synthetic data for a dry run")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--files", type=int, default=200, help="snapshots per test")
    p.add_argument("--samples", type=int, default=SNAPSHOT_SAMPLES, help="samples per snapshot")
    p.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    from . import pipeline  # imported here so --help stays fast

    if args.command == "extract":
        pipeline.run_extract(args.data, args.features, args.workers)
    elif args.command == "analyze":
        pipeline.run_analysis(args.features, args.out, tuple(args.baseline), args.persistence,
                              diagnose=not args.no_diagnose)
    elif args.command == "all":
        pipeline.run_extract(args.data, args.features, args.workers)
        pipeline.run_analysis(args.features, args.out)
    elif args.command == "synthetic":
        from .synthetic import generate_synthetic_ims
        root = generate_synthetic_ims(Path(args.out), args.files, args.samples, seed=args.seed)
        print(f"Synthetic IMS-format data written to {root}")


if __name__ == "__main__":
    main()
