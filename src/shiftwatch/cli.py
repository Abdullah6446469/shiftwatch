"""Command-line interface: ``shiftwatch detect`` and ``shiftwatch benchmark``."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .benchmark import (
    plot_detection,
    plot_estimation,
    run_detection_benchmark,
    run_estimation_benchmark,
    save,
)
from .detectors import DriftMonitor


def _load(path: str) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="shiftwatch", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("detect", help="compare two numeric CSV files (header row required)")
    d.add_argument("reference")
    d.add_argument("current")
    d.add_argument("--alpha", type=float, default=0.05)

    b = sub.add_parser("benchmark", help="reproduce the benchmarks in docs/")
    b.add_argument("kind", choices=["detection", "estimation"])
    b.add_argument("--out", default="docs")
    b.add_argument("--trials", type=int, default=100)

    args = p.parse_args(argv)
    if args.cmd == "detect":
        monitor = DriftMonitor(alpha=args.alpha).fit(_load(args.reference))
        report = monitor.check(_load(args.current))
        print(json.dumps({k: vars(v) for k, v in report.items()}, indent=2))
        return 1 if any(r.drifted for r in report.values()) else 0

    if args.kind == "detection":
        res = run_detection_benchmark(trials=args.trials)
        save(res, f"{args.out}/detection_results.json")
        plot_detection(res, f"{args.out}/detection_power.png")
    else:
        res = run_estimation_benchmark()
        save(res, f"{args.out}/estimation_results.json")
        plot_estimation(res, f"{args.out}/estimation.png")
    print(f"saved results to {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
