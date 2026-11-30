"""Train/validation-selected frozen node classification."""
import torch

from .solver import LAMBDAS, fit


def evaluate(z, evaluation_path, classes, *, protocol="standard", split_ids=None):
    source = torch.load(evaluation_path, map_location="cpu", weights_only=True)
    y, masks = source["labels"], source["masks"]
    reports, selected = [], []
    z = z.double()
    split_ids = list(range(len(masks))) if split_ids is None else split_ids
    for split in split_ids:
        train, val, _ = masks[split]
        center = z[train].mean(0)
        scale = (z[train] - center).square().mean().sqrt().clamp_min(1e-12)
        coords = ((z - center) / scale).numpy()
        candidates, weights = [], []
        for lam in LAMBDAS:
            w, b, diagnostics = fit(coords[train.numpy()], y[train].numpy(), classes, lam, protocol=protocol)
            correct = int(((coords[val.numpy()] @ w + b).argmax(1) == y[val].numpy()).sum())
            candidates.append(dict(diagnostics, validation_correct=correct, validation_count=int(val.sum())))
            weights.append((w, b))
        if not all(row["converged"] for row in candidates):
            raise RuntimeError(f"INCOMPLETE solver grid for split {split}: {candidates}")
        winner = max(range(len(candidates)), key=lambda i: (candidates[i]["validation_correct"], LAMBDAS[i]))
        reports.append(dict(split=split, regularization=LAMBDAS[winner], candidates=candidates))
        selected.append((coords, *weights[winner]))
    # All validation choices are fixed before any test labels are indexed.
    for report, (coords, w, b), test in zip(reports, selected, masks[split_ids, 2]):
        logits = torch.from_numpy(coords[test.numpy()] @ w + b)
        labels = y[test]
        pred = logits.argmax(1)
        counts = torch.bincount(labels * classes + pred, minlength=classes**2).reshape(classes, classes)
        denom = (counts.sum(0) + counts.sum(1)).clamp_min(1)
        report.update(accuracy=float((pred == labels).double().mean()),
                      macro_f1=float((2 * counts.diag().double() / denom).mean()),
                      ce=float(torch.nn.functional.cross_entropy(logits, labels)))
    return reports
