"""Paths and serialization shared by training and evaluation."""
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_save(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def write_text(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_graph(dataset):
    folder = PROJECT / "data/prepared" / dataset
    manifest = read_json(folder / "manifest.json")
    graph_path = folder / "graph.pt"
    if sha(graph_path) != manifest["prepared_sha256"]["graph.pt"]:
        raise ValueError(f"Prepared graph checksum differs: {graph_path}")
    return torch.load(graph_path, map_location="cpu", weights_only=True), manifest
