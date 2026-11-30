"""Train RefCC or a matched ablation on a prepared graph."""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch

from refcc.encoder import train_attribute_encoder
from refcc.io import PROJECT, atomic_save, load_graph, read_json, seed_all, sha, write_json
from refcc.losses import ablation_loss, correction_loss
from refcc.model import RefCC, VARIANTS
from refcc.preparation import DATASETS
from refcc.propagation import chunked_power_diagonals, dense_power_diagonals, graph_operators

LARGE_GRAPHS = {"roman-empire", "amazon-ratings"}


def train(args):
    torch.set_num_threads(4)
    config = read_json(PROJECT / "configs/refcc.json")
    objective = config["objective"]
    device = torch.device("cuda", 0) if args.device == "cuda" else torch.device("cpu")
    graph, manifest = load_graph(args.dataset)
    x, edges = graph["x"].to(device), graph["edges"].to(device)
    steps = args.smoke_steps or config["epochs"]
    out = args.output or PROJECT / "results" / ("smoke" if args.smoke_steps else "runs") / args.variant / args.dataset / str(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "checkpoint.pt"
    if path.exists() != args.resume:
        raise ValueError("Use --resume exactly when the run checkpoint already exists")
    identity = {"variant": args.variant, "dataset": args.dataset, "seed": args.seed,
                "steps": steps, "smoke": args.smoke_steps is not None, "device": str(device),
                "torch": str(torch.__version__), "config": config, "data": manifest["prepared_sha256"]}
    previous = torch.load(path, map_location="cpu", weights_only=True) if args.resume else None
    if previous is not None:
        if previous["identity"] != identity:
            raise ValueError("Resume configuration or dataset differs")
        anchor = previous["anchor"]
    elif args.anchor_checkpoint:
        parent = torch.load(args.anchor_checkpoint, map_location="cpu", weights_only=True)
        parent_run = parent["identity"]
        if (parent_run["variant"] != "refcc" or parent_run["dataset"] != args.dataset
                or parent_run["smoke"] or parent_run["config"] != config
                or parent_run["data"] != identity["data"] or len(parent["history"]) != config["epochs"]):
            raise ValueError("Expected a complete RefCC checkpoint with the matching attribute initialization protocol")
        anchor = parent["anchor"]
    else:
        anchor = train_attribute_encoder(x, config, device, 1 if args.smoke_steps else config["attribute_pretrain"]["epochs"])

    seed_all(args.seed)
    model = RefCC(x.shape[1], config, anchor, args.seed, args.variant).to(device)
    ops = graph_operators(edges, len(x))
    gamma = {"gamma_0": 0, "gamma_1": 1}.get(args.variant)
    diagonal_builder = chunked_power_diagonals if args.dataset in LARGE_GRAPHS or gamma is not None else dense_power_diagonals
    diags = None if args.variant == "no_propagation" else diagonal_builder(ops, config["degree"])
    rng = torch.Generator(device=device).manual_seed(args.seed + 100000)
    rng_entries = torch.Generator(device=device).manual_seed(args.seed + 940006)
    seed_all(args.seed + 400000)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=objective["lr"], weight_decay=objective["weight_decay"])
    history = []
    if previous is not None:
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        rng.set_state(previous["rng"])
        rng_entries.set_state(previous["entry_rng"])
        torch.set_rng_state(previous["cpu_rng"])
        random.setstate(previous["python_rng"])
        kind, keys, pos, has_gauss, cached = previous["numpy_rng"]
        np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
        if device.type == "cuda":
            torch.cuda.set_rng_state(previous["cuda_rng"], device)
        history = previous["history"]

    for step in range(len(history) + 1, steps + 1):
        started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if args.variant == "refcc" or gamma is not None:
            loss, terms = correction_loss(model, x, ops, diags, rng, rng_entries, objective, gamma_override=gamma)
        else:
            loss, terms = ablation_loss(model, x, ops, diags, rng, rng_entries, objective, args.variant)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite objective")
        if args.variant != "no_latent":
            model.update_target(objective["momentum"])
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(grad).all() for grad in gradients):
            raise FloatingPointError("Invalid gradients")
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        history.append({"step": step, "loss": float(loss.detach()), "seconds": time.perf_counter() - started, **terms})
        kind, keys, pos, has_gauss, cached = np.random.get_state()
        atomic_save(path, {"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "anchor": anchor, "history": history, "rng": rng.get_state(), "entry_rng": rng_entries.get_state(),
                           "cpu_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                           "numpy_rng": (kind, keys.tolist(), pos, has_gauss, cached),
                           "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None})
        print(f"{args.variant} {args.dataset} seed={args.seed} step={step} loss={history[-1]['loss']:.6f}", flush=True)

    branches = model.representations(x, ops)
    if not all(torch.isfinite(value).all() for value in branches.values()):
        raise FloatingPointError("Invalid representation")
    atomic_save(out / "embeddings.pt", branches["Z"])
    atomic_save(out / "branches.pt", branches)
    atomic_save(out / "node_order.pt", torch.arange(len(x)))
    write_json(out / "pretrain.json", {"identity": identity, "completed": len(history) == steps,
                                       "smoke": identity["smoke"], "steps": len(history),
                                       "checkpoint_sha256": sha(path),
                                       "embeddings_sha256": sha(out / "embeddings.pt"),
                                       "branches_sha256": sha(out / "branches.pt")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="refcc")
    parser.add_argument("--seed", choices=(2, 3, 4), type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--anchor-checkpoint", type=Path)
    parser.add_argument("--smoke-steps", type=int, choices=range(1, 51), metavar="N")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; choose --device cpu or install a CUDA build")
    if args.anchor_checkpoint and (args.variant not in {"gamma_0", "gamma_1"} or args.resume):
        parser.error("--anchor-checkpoint is available for a new fixed-routing run")
    train(args)


if __name__ == "__main__":
    main()
