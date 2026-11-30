"""Train one pinned baseline on the frozen unlabeled graph and export its native readout."""
import argparse
from importlib.metadata import version
import json
import os
import platform
from pathlib import Path
import random
import time
import traceback

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch

from baselines.native import Native, VENDOR
from refcc.io import PROJECT, atomic_save, write_text, sha
from refcc.preparation import DATASETS

CONFIG = PROJECT / "configs"

METHODS = ("GRACE", "CCA-SSG", "BGRL", "GraphMAE2", "PolyGCL",
           "GraphMAE", "GraphACL", "HLCL", "DGMAE")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run(args):
    config = read(CONFIG / "baselines.json")[args.method][args.dataset]
    config.update(method=args.method, dataset=args.dataset, seed=args.seed)
    if not config.get("approved", False) and not args.smoke_steps:
        raise RuntimeError("Baseline recipe has not passed native implementation checks")
    sources = read(CONFIG / "upstreams.json")[args.method]
    for name, digest in sources["files"].items():
        if sha(VENDOR / args.method / name) != digest:
            raise ValueError(f"Upstream source hash mismatch: {name}")
    data = PROJECT / "data/prepared" / args.dataset
    metadata = read(data / "manifest.json")
    if sha(data / "graph.pt") != metadata["prepared_sha256"]["graph.pt"]:
        raise ValueError("Frozen graph hash mismatch")
    graph = torch.load(data / "graph.pt", map_location="cpu", weights_only=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    seed_all(args.seed)
    output = (args.output or PROJECT / ("results/smoke/baselines" if args.smoke_steps else "results/classification/baselines") /
              args.method / args.dataset / str(args.seed)).resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "latest.pt"
    if checkpoint.exists() != args.resume:
        raise ValueError("Existing checkpoint requires --resume; --resume requires a checkpoint")
    identity = dict(method=args.method, dataset=args.dataset, seed=args.seed, config=config,
                    data=metadata["prepared_sha256"], upstream=sources,
                    adapter_sha256=sha(VENDOR.parent / "native.py"),
                    polygcl_backend_sha256=sha(VENDOR.parent / "polygcl.py"),
                    runner_sha256=sha(Path(__file__)), smoke_steps=args.smoke_steps,
                    environment={p: version(p) for p in ("torch", "numpy", "scipy", "dgl", "torch-geometric", "torch-sparse")},
                    python=platform.python_version(), platform=platform.platform(),
                    gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    device=str(device))
    work = output / "work"
    work.mkdir(exist_ok=True)
    os.chdir(work)
    native = Native(args.method, config, graph["x"].to(device), graph["edges"].to(device),
                    device, work)
    history, elapsed, best, best_state, waiting = [], 0.0, float("inf"), None, 0
    peak = 0
    if args.resume:
        old = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if old["identity"] != identity:
            raise ValueError("Resume source/config/data identity differs")
        native.model.load_state_dict(old["model"], strict=True)
        native.opt.load_state_dict(old["optimizer"])
        if native.scheduler:
            native.scheduler.load_state_dict(old["scheduler"])
        native.extra = old["extra"]
        native.random.set_state(old["private_numpy"])
        if args.method == "HLCL":
            from torch_geometric.data import Data
            native.subgraphs = [Data(**s).to(device) for s in old["subgraphs"]]
        if old.get("last_embeddings") is not None:
            native.last_embeddings = old["last_embeddings"].to(device)
        history, elapsed = old["history"], old["seconds"]
        best, best_state, waiting, peak = old["best"], old["best_state"], old["waiting"], old["peak"]
        random.setstate(old["python_rng"])
        np.random.set_state(old["numpy_rng"])
        torch.set_rng_state(old["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(old["cuda_rng"], device)
        del old
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()

    def save():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        value = dict(identity=identity, model=native.model.state_dict(), optimizer=native.opt.state_dict(),
                     scheduler=native.scheduler.state_dict() if native.scheduler else None,
                     extra=native.extra, private_numpy=native.random.get_state(),
                     subgraphs=[s.cpu().to_dict() for s in native.subgraphs] if args.method == "HLCL" else None,
                     last_embeddings=getattr(native, "last_embeddings", None),
                     history=history, seconds=elapsed + time.perf_counter() - started,
                     best=best, best_state=best_state, waiting=waiting, peak=peak,
                     python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                     cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        atomic_save(checkpoint, value)
        if args.method == "HLCL":
            native.subgraphs = [s.to(device) for s in native.subgraphs]
        write_text(output / "train.jsonl", "".join(json.dumps(r) + "\n" for r in history))

    budget = args.smoke_steps or config["epochs"]
    save()
    for epoch in range(len(history), budget):
        loss = native.step(epoch)
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite baseline loss")
        history.append(dict(epoch=epoch + 1, loss=loss))
        if args.method == "PolyGCL":
            if loss < best:
                best, waiting = loss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in native.model.state_dict().items()}
            else:
                waiting += 1
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        stop = args.method == "PolyGCL" and waiting >= config["parameters"]["patience"]
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == budget or stop:
            save()
            print(args.method, args.dataset, args.seed, epoch + 1, loss, flush=True)
        if stop and not args.smoke_steps:
            break
    if best_state is not None:
        native.model.load_state_dict(best_state)
    z = native.embeddings()
    if z.ndim != 2 or len(z) != metadata["nodes"] or not torch.isfinite(z).all():
        raise ValueError("Baseline native embeddings have invalid shape or values")
    atomic_save(output / "embeddings.pt", z)
    atomic_save(output / "node_order.pt", torch.arange(metadata["nodes"]))
    atomic_save(output / "encoder.pt", native.model.state_dict())
    report = dict(identity=identity, completed=True, smoke=args.smoke_steps is not None,
                  epochs_completed=len(history), selection=config["selection"], readout=config["readout"],
                  native_dim=z.shape[1], training_seconds=elapsed + time.perf_counter() - started,
                  parameters=sum(p.numel() for p in native.model.parameters()), tuning_trials=0,
                  peak_allocated_mib=peak / 2**20, data_manifest=metadata,
                  checkpoint_sha256=sha(checkpoint), encoder_sha256=sha(output / "encoder.pt"),
                  embeddings_sha256=sha(output / "embeddings.pt"),
                  node_order="frozen dataset row indices", origin="new_training")
    write_text(output / "pretrain.json", json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--seed", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-steps", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    try:
        run(args)
    except Exception:
        folder = (args.output or PROJECT / ("results/smoke/baselines" if args.smoke_steps else "results/classification/baselines") /
                  args.method / args.dataset / str(args.seed)).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        write_text(folder / "failure.json", json.dumps(dict(error=traceback.format_exc()), indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
