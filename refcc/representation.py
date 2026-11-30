"""Validation-only ridge probes of the individual and fused representations."""
import hashlib
import zipfile

import numpy as np
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

ALPHA = 0.01


def dev_partitions(path, manifest):
    """Load tensor metadata only, then read the development storage slices."""
    n = manifest["nodes"]
    classes = manifest["classes"]
    with FakeTensorMode():
        info = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    labels, masks = info["labels"], info["masks"]
    label_offset = labels.untyped_storage()._checkpoint_offset
    mask_offset = masks.untyped_storage()._checkpoint_offset
    if (
        labels.shape != (n,) or labels.dtype != torch.int64 or labels.stride() != (1,)
        or masks.shape != (10, 3, n) or masks.dtype != torch.bool or masks.stride() != (3*n, n, 1)
        or labels.storage_offset() != 0 or masks.storage_offset() != 0
        or label_offset is None or mask_offset is None
    ):
        raise ValueError(f"Unsupported storage layout: {path}")
    with zipfile.ZipFile(path) as archive:
        byteorder = next(info for info in archive.infolist() if info.filename.endswith("/byteorder"))
        stores = [info for info in archive.infolist() if "/data/" in info.filename]
        if (archive.read(byteorder) != b"little"
                or sorted(info.file_size for info in stores) != sorted([8*n, 30*n])
                or any(info.compress_type != zipfile.ZIP_STORED for info in stores)):
            raise ValueError(f"Unsupported archive storage: {path}")
    with path.open("rb", buffering=0) as stream:
        for split in range(10):
            stream.seek(mask_offset + 3 * n * split)
            raw = np.frombuffer(stream.read(2*n), dtype=np.uint8).reshape(2, n)
            if (np.any(raw > 1) or np.any(raw.sum(0) > 1)
                    or raw.sum(1).tolist() != manifest["counts"][split][:2]):
                raise ValueError(f"Development partition mismatch: {path}, split {split}")
            if "splits" in manifest:
                for role, row in zip(("train", "val"), raw):
                    expected = manifest["splits"][split]["partition_sha256"][role]
                    if hashlib.sha256(row.tobytes()).hexdigest() != expected:
                        raise ValueError(f"Partition digest mismatch: {path}, split {split}/{role}")
            ids = np.flatnonzero(raw.any(axis=0))
            # Separate contiguous train/validation spans from test nodes before any read.
            segments = np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1)
            y = np.full(n, -1, dtype=np.int64)
            for segment in segments:
                first = int(segment[0])
                stream.seek(label_offset + 8 * first)
                y[segment] = np.frombuffer(stream.read(8 * len(segment)), dtype="<i8")
            train, val = raw.astype(bool)
            if np.any(y[train | val] < 0) or np.any(y[train | val] >= classes):
                raise ValueError(f"Invalid train/validation labels: {path}, split {split}")
            yield train, val, y


def ridge(features, train, labels, classes, alpha=.01):
    y = np.eye(classes)[labels]
    intercept = y.mean(axis=0)
    z = features[train]
    # Primal/dual give identical closed-form solutions. No validation input.
    if z.shape[1] <= len(z):
        w = np.linalg.solve(z.T @ z / len(z)+alpha*np.eye(z.shape[1]), z.T @ (y-intercept)/len(z))
    else:
        dual = np.linalg.solve(z @ z.T / len(z)+alpha*np.eye(len(z)), y-intercept)
        w = z.T @ dual/len(z)
    return features @ w+intercept, w, intercept


def metrics(y, prediction, classes):
    if len(y) == 0:
        return {"count": 0, "accuracy": None, "macro_f1": None}
    f1 = []
    for c in range(classes):
        tp = np.sum((y == c) & (prediction == c))
        denominator = np.sum(y == c)+np.sum(prediction == c)
        f1.append(float(2*tp/denominator) if denominator else 0.)
    return {"count": len(y), "accuracy": float(np.mean(y == prediction)),
            "macro_f1": float(np.mean(f1))}


def ridge_scores(z, train, val, y, classes):
    train_z = z[train]
    center = train_z.mean(0)
    scale = (train_z - center).square().mean().sqrt().clamp_min(1e-12)
    features = ((z[train | val] - center) / scale).numpy()
    is_train = train[train | val]
    logits, _, _ = ridge(features, is_train, y[train], classes, alpha=ALPHA)
    pred = logits[~is_train].argmax(1)
    return metrics(y[val], pred, classes)
