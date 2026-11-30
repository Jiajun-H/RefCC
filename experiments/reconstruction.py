"""Measure paired reconstruction error on the fixed validation partition."""
import argparse
from pathlib import Path

import numpy as np
import torch

from refcc.io import load_graph, read_json, sha, write_json
from refcc.model import RefCC
from refcc.propagation import graph_operators
from refcc.reconstruction import scores_for_run, validation_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Distinct seeds for one model and dataset")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    dataset = variant = config = smoke = None
    seeds = set()
    for run in args.runs:
        record = read_json(run / "pretrain.json")
        identity = record["identity"]
        seed = identity["seed"]
        if not record["completed"] or identity["variant"] not in {"refcc", "direct_fusion"} or seed in seeds:
            parser.error("Provide complete runs for RefCC or Direct Fusion with distinct seeds")
        seeds.add(seed)
        if dataset is None:
            dataset, variant, config = (identity[k] for k in ("dataset", "variant", "config"))
            smoke = record["smoke"]
            graph, manifest = load_graph(dataset)
            validation = validation_mask(dataset)
            nodes = validation.nonzero().flatten().to(device)
            x = graph["x"]
            ops = graph_operators(graph["edges"].to(device), len(x))
            totals = np.zeros((3, len(nodes), 3), dtype=np.float64)
            counts = np.zeros((3, len(nodes)), dtype=np.int64)
        if (identity["dataset"], identity["variant"], identity["config"], identity["data"], record["smoke"]) != (
                dataset, variant, config, manifest["prepared_sha256"], smoke):
            parser.error("All runs must share the same model, settings and dataset")
        checkpoint = run / "checkpoint.pt"
        if sha(checkpoint) != record["checkpoint_sha256"]:
            raise ValueError("Checkpoint checksum differs")
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["identity"] != identity:
            raise ValueError("Checkpoint identity differs")
        model = RefCC(x.shape[1], config, state["anchor"], seed, variant)
        model.load_state_dict(state["model"], strict=True)
        model.to(device).eval()
        for _, _, eligible, remasked, scores in scores_for_run(model, x, ops, nodes, config["objective"], device):
            rows = np.flatnonzero(eligible)
            for count, total, take in zip(counts, totals, (slice(None), ~remasked, remasked)):
                count[rows[take]] += 1
                total[rows[take]] += scores[take]
    summaries = []
    for name, count, total in zip(("all", "visible", "remasked"), counts, totals):
        active = count > 0
        if not active.any():
            summaries.append({"state": name, "nodes": 0, "pairs": 0})
            continue
        values = total[active] / count[active, None]
        summaries.append({"state": name, "nodes": int(active.sum()), "pairs": int(count.sum()),
                          "reference_sce": float(values[:, 0].mean()), "second_sce": float(values[:, 1].mean()),
                          "mean_decrease": float(values[:, 2].mean()), "median_decrease": float(np.median(values[:, 2])),
                          "fraction_improved": float((values[:, 2] > 0).mean())})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"dataset": dataset, "variant": variant, "seeds": sorted(seeds), "validation_split": 0,
                             "smoke": smoke, "states": summaries})


if __name__ == "__main__":
    main()
