"""Evaluate attribute, propagation and fused embeddings with validation ridge probes."""
import argparse
from pathlib import Path

import torch

from refcc.io import PROJECT, read_json, sha, write_json
from refcc.representation import dev_partitions, ridge_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    record = read_json(args.run / "pretrain.json")
    identity = record["identity"]
    branches = args.run / "branches.pt"
    if not record["completed"] or sha(branches) != record["branches_sha256"]:
        raise ValueError("Expected a complete training run with verified branch tensors")
    data = PROJECT / "data/prepared" / identity["dataset"]
    manifest = read_json(data / "manifest.json")
    if identity["data"] != manifest["prepared_sha256"]:
        raise ValueError("Development partitions differ from training inputs")
    vectors = torch.load(branches, map_location="cpu", weights_only=True)
    rows = []
    for split, (train, val, labels) in enumerate(dev_partitions(data / "evaluation.pt", manifest)):
        scores = {key: ridge_scores(value.double(), train, val, labels, manifest["classes"])
                  for key, value in vectors.items()}
        rows.append({"split": split, "branches": scores})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"dataset": identity["dataset"], "variant": identity["variant"], "seed": identity["seed"],
                             "smoke": record["smoke"], "splits": rows})


if __name__ == "__main__":
    main()
