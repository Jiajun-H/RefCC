"""Data loading and split validation."""
from dataclasses import dataclass, field
import hashlib
import pickle
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch


@dataclass
class GraphData:
    x: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor
    train_idx: torch.Tensor
    val_idx: torch.Tensor
    test_idx: torch.Tensor
    meta: dict = field(default_factory=dict)

    @property
    def num_classes(self):
        return int(self.y.max()) + 1

    def validate(self, *, evaluate_heldout_labels=True):
        n = len(self.x)
        if self.x.ndim != 2 or self.y.shape != (n,):
            raise ValueError("Expected x [N,F] and y [N].")
        if not torch.isfinite(self.x).all():
            raise ValueError("Features must be finite.")
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2,E].")
        if self.edge_index.numel():
            if self.edge_index.min() < 0 or self.edge_index.max() >= n:
                raise ValueError("Edge endpoint outside graph.")
            if not (self.edge_index[0] < self.edge_index[1]).all():
                raise ValueError("Edges must be unique undirected pairs u < v, without loops.")
            if torch.unique(self.edge_index, dim=1).shape[1] != self.edge_index.shape[1]:
                raise ValueError("Duplicate edges.")
        seen = set()
        for name in ("train_idx", "val_idx", "test_idx"):
            idx = getattr(self, name)
            ids = idx.tolist()
            if idx.ndim != 1 or not ids or min(ids) < 0 or max(ids) >= n:
                raise ValueError(f"Invalid or empty {name}.")
            if len(set(ids)) != len(ids) or seen.intersection(ids):
                raise ValueError("Duplicate or overlapping train/val/test splits.")
            if (name != "test_idx" or evaluate_heldout_labels) and (self.y[idx] < 0).any():
                raise ValueError("An evaluated node has an unknown label.")
            seen.update(ids)
        return self

    def to(self, device):
        return GraphData(**{name: getattr(self, name).to(device) for name in
                           ("x", "y", "edge_index", "train_idx", "val_idx", "test_idx")},
                         meta=self.meta.copy())


def canonical_edges(edges, n):
    edges = np.asarray(edges, dtype=np.int64)
    if edges.size == 0:
        return torch.empty((2, 0), dtype=torch.long)
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("Expected edges [2,E].")
    if edges.min() < 0 or edges.max() >= n:
        raise ValueError("Invalid edge endpoint.")
    pairs = np.sort(edges.T, axis=1)
    pairs = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)
    return torch.as_tensor(pairs.T.copy(), dtype=torch.long)


def load_planetoid(name, root, *, search_mode=False):
    if name not in {"cora", "citeseer", "pubmed"}:
        raise ValueError("Supported Planetoid names: cora, citeseer, pubmed.")
    root = Path(root)
    objects, source_hashes = [], {}
    for suffix in ("x", "y", "tx", "ty", "allx", "ally", "graph"):
        if search_mode and suffix == "ty":
            # The source file contains only held-out targets. Feature loading
            # and the public label view do not require it at all.
            objects.append(None)
            continue
        path = root / f"ind.{name}.{suffix}"
        raw = path.read_bytes()
        source_hashes[path.name] = hashlib.sha256(raw).hexdigest()
        objects.append(pickle.loads(raw, encoding="latin1"))
    x, y, tx, ty, allx, ally, graph = objects
    index_path = root / f"ind.{name}.test.index"
    source_hashes[index_path.name] = hashlib.sha256(index_path.read_bytes()).hexdigest()
    order = np.loadtxt(index_path, dtype=np.int64)
    ordered = np.sort(order)
    if name == "citeseer":
        full = np.arange(ordered.min(), ordered.max() + 1)
        extended = sp.lil_matrix((len(full), x.shape[1]))
        extended[ordered - full[0]] = tx
        tx = extended
        if not search_mode:
            extended_y = np.zeros((len(full), y.shape[1]))
            extended_y[ordered - full[0]] = ty
            ty = extended_y
    features = sp.vstack((allx, tx)).tolil()
    features[order] = features[ordered]
    row_sum = np.asarray(features.sum(axis=1)).ravel()
    inv = np.divide(1., row_sum, out=np.zeros_like(row_sum, dtype=float), where=row_sum != 0)
    features = (sp.diags(inv) @ features).toarray().astype(np.float32)
    if search_mode:
        # Class labels outside the development split never enter this view.
        labels = np.full(features.shape[0], -1, dtype=np.int64)
        public = np.arange(len(y) + 500)
        public_onehot = ally[public]
        labels[public] = public_onehot.argmax(axis=1)
        labels[public[public_onehot.sum(axis=1) == 0]] = -1
    else:
        onehot = np.vstack((ally, ty))
        onehot[order] = onehot[ordered]
        labels = onehot.argmax(axis=1).astype(np.int64)
        labels[onehot.sum(axis=1) == 0] = -1
    pairs = [(int(u), int(v)) for u, neighbors in graph.items() for v in neighbors]
    data = GraphData(
        torch.from_numpy(features), torch.from_numpy(labels),
        canonical_edges(np.asarray(pairs).T, len(features)),
        torch.arange(len(y)), torch.arange(len(y), len(y) + 500),
        torch.as_tensor(ordered),
        {"dataset": name, "split": "Planetoid public fixed split", "source_sha256": source_hashes,
         "features": "row normalized", "graph": "unweighted undirected; unit self-loops in model"},
    )
    return data.validate(evaluate_heldout_labels=not search_mode)
