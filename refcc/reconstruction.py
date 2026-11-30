"""Paired masked reconstruction probes on validation nodes."""
import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F

from .io import PROJECT
from .masking import entry_mask, node_mask
from .propagation import propagate

OFFICIAL_NPZ = {"roman-empire", "amazon-ratings"}
CITESEER_FORMAL_EXCLUSIONS = (2682, 2781, 3305, 3306)
CITESEER_FORMAL_VAL_SHA256 = "c018bb7aad93bb5cdd3a282260327826417042489c37cd9cf45ea0eaf6b20527"


def validation_mask(dataset):
    if dataset in OFFICIAL_NPZ:
        name = dataset.replace("-", "_")
        path = PROJECT / "data/raw" / dataset / f"{name}.npz"
        with np.load(path, allow_pickle=False) as source:
            val = source["val_masks"][0]
        selector = "val_masks[0]"
    else:
        name = "film" if dataset == "actor" else dataset
        path = PROJECT / "data/raw" / dataset / f"{name}_split_0.6_0.2_0.npz"
        with np.load(path, allow_pickle=False) as source:
            val = source["val_mask"]
        selector = "val_mask"
    if val.ndim != 1 or not np.isin(val, (0, 1)).all():
        raise ValueError(f"Invalid validation mask: {dataset}")
    validation = torch.from_numpy(val.astype(bool))
    n_raw_val = int(validation.sum())
    exclusions = []
    if dataset == "citeseer":
        # These four differences were verified against only the prepared validation
        # Boolean storage range. Apply them without opening evaluation.pt.
        exclusions = list(CITESEER_FORMAL_EXCLUSIONS)
        if not validation[exclusions].all():
            raise ValueError("CiteSeer raw/public split does not include the verified exclusions")
        validation[exclusions] = False
    digest = hashlib.sha256(validation.numpy().tobytes()).hexdigest()
    if dataset == "citeseer" and digest != CITESEER_FORMAL_VAL_SHA256:
        raise ValueError("CiteSeer validation mask does not match the prepared validation mask")
    manifest = json.loads((PROJECT / "data/prepared" / dataset / "manifest.json").read_text(encoding="utf-8"))
    if int(validation.sum()) != manifest["counts"][0][1]:
        raise ValueError(f"{dataset}: validation count differs from the prepared manifest")
    if dataset in OFFICIAL_NPZ and digest != manifest["splits"][0]["partition_sha256"]["val"]:
        raise ValueError(f"{dataset}: validation hash differs from official manifest")
    return validation


def cpu_generator(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def hidden_coordinates(values, mask):
    return values[mask].view(len(values), mask.shape[1] // 2)


def sce_rows(prediction, target, gamma):
    return (1 - (F.normalize(prediction, dim=1) * F.normalize(target, dim=1)).sum(1)).pow(gamma)


def predict(model, attributes, remask, ops, recipe):
    we, wg = model.encoder_to_decoder.weight.split(attributes.shape[1], dim=1)
    ego = F.linear(attributes, we)
    token = model.dec_mask_token.to(attributes.dtype)
    reference_input = torch.where(remask[:, None], token, ego)
    visible = torch.where(remask[:, None], 0.0, attributes) * (1.0 / (1.0 - recipe["remask_rate"]))
    propagated = propagate(model.online.propagator, visible, ops, None, detach_diag=False)
    graph = F.linear(propagated, wg)
    edges = ops["edges_with_loops"]
    reference = model.decoder(reference_input, edges)
    if model.variant == "direct_fusion":
        second = model.decoder(reference_input + graph, edges)
    else:
        second = reference + model.decoder(graph, edges)
    return reference, second


@torch.inference_mode()
def scores_for_run(model, x, ops, val_ids, recipe, device):
    """Yield paired scores before pooling over draws and seeds."""
    features = x.to(device)
    for m in range(3):
        mask = entry_mask(x, cpu_generator(23001 + m)).to(device)
        val_mask = mask[val_ids]
        targets = hidden_coordinates(features[val_ids], val_mask)
        keep = targets.square().sum(1) > 0
        nodes = val_ids[keep]
        mask_rows = val_mask[keep]
        targets = targets[keep]
        attrs = model.online.encoder(torch.where(mask, model.enc_mask_token.to(features.dtype), features))
        for r in range(3):
            remask = node_mask(len(x), recipe["remask_rate"], cpu_generator(23101 + 3 * m + r), "cpu").to(device)
            a, b = (sce_rows(hidden_coordinates(pred[nodes], mask_rows), targets, recipe["sce_gamma"])
                    .cpu().numpy().astype(np.float64)
                    for pred in predict(model, attrs, remask, ops, recipe))
            yield m, r, keep.cpu().numpy(), remask[nodes].cpu().numpy(), np.column_stack((a, b, a - b))
