"""Summarize the three seeds for a complete ten-split classification result."""
import argparse
from pathlib import Path
from statistics import mean, stdev

from refcc.io import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluations", nargs=3, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = [read_json(path) for path in args.evaluations]
    if {run["seed"] for run in runs} != {2, 3, 4} or len({(r["method"], r["dataset"]) for r in runs}) != 1:
        parser.error("Provide seeds 2, 3 and 4 from one method and dataset")
    if any(run["smoke"] or [s["split"] for s in run["splits"]] != list(range(10)) for run in runs):
        parser.error("Each evaluation must contain all ten formal splits")
    agg = {}
    for key in ("accuracy", "macro_f1"):
        values = [mean(run["splits"][split][key] for run in runs) for split in range(10)]
        agg[key] = {"mean": mean(values), "sample_std": stdev(values), "by_split": values}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"dataset": runs[0]["dataset"], "method": runs[0]["method"],
                             "protocols": {str(r["seed"]): r["protocol"] for r in runs}, "metrics": agg})


if __name__ == "__main__":
    main()
