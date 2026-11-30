"""Evaluate frozen node representations from a local training run."""
import argparse
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import scipy
import torch

from refcc.evaluation import evaluate
from refcc.io import PROJECT, read_json, sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--protocol", choices=("standard", "R", "E"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke-split", type=int, choices=range(10), metavar="N",
                        help="Run one split and label the output as a smoke evaluation")
    args = parser.parse_args()
    if (np.__version__, scipy.__version__, str(torch.__version__).split("+")[0]) != ("2.2.6", "1.15.3", "2.8.0"):
        parser.error("Frozen evaluation requires the versions in requirements.txt")
    torch.set_num_threads(4)
    run = args.run
    record = read_json(run / "pretrain.json")
    if not record["completed"] or (record["smoke"] and args.smoke_split is None):
        parser.error("A completed formal run is required; use --smoke-split for a smoke evaluation")
    identity = record["identity"]
    dataset = identity["dataset"]
    method = identity.get("method", identity.get("variant"))
    data = PROJECT / "data/prepared" / dataset
    manifest = read_json(data / "manifest.json")
    target = data / "evaluation.pt"
    checksum = manifest["prepared_sha256"]["evaluation.pt"]
    if identity["data"]["evaluation.pt"] != checksum or sha(target) != checksum:
        raise ValueError("Evaluation data differs from the training run")
    embeddings = run / "embeddings.pt"
    if sha(embeddings) != record["embeddings_sha256"]:
        raise ValueError("Frozen embedding checksum differs")
    z = torch.load(embeddings, map_location="cpu", weights_only=True)
    if z.ndim != 2 or len(z) != manifest["nodes"] or not torch.isfinite(z).all():
        raise ValueError("Invalid frozen embeddings")
    overrides = read_json(PROJECT / "configs/evaluation.json")["baseline_overrides"]
    protocol = args.protocol or overrides.get(method, {}).get(dataset, {}).get(str(identity["seed"]), "standard")
    smoke = args.smoke_split is not None
    output = args.output or run / ("evaluation-smoke.json" if smoke else f"evaluation-{protocol}.json")
    if output.exists():
        parser.error(f"Output already exists: {output}")
    scores = evaluate(z, target, manifest["classes"], protocol=protocol,
                      split_ids=[args.smoke_split] if smoke else None)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {"dataset": dataset, "method": method, "seed": identity["seed"],
                        "protocol": protocol, "smoke": smoke, "splits": scores,
                        "embeddings_sha256": record["embeddings_sha256"]})
    print(output)


if __name__ == "__main__":
    main()
