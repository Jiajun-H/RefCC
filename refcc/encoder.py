"""Attribute encoder and initialization on paired feature views."""
import torch
from torch import nn

from .io import seed_all
from .losses import cca_loss
from .masking import feature_view


def attribute_encoder(input_dim, width):
    return nn.Sequential(
        nn.Linear(input_dim, width), nn.BatchNorm1d(width), nn.PReLU(),
        nn.Linear(width, width), nn.BatchNorm1d(width), nn.PReLU(),
    )


def train_attribute_encoder(x, config, device, steps):
    seed_all(0)
    encoder = attribute_encoder(x.shape[1], config["branch_dim"]).to(device)
    recipe = config["attribute_pretrain"]
    optimizer = torch.optim.Adam(encoder.parameters(), lr=recipe["lr"],
                                 weight_decay=recipe["weight_decay"])
    rng = torch.Generator(device=device).manual_seed(600000)
    for _ in range(steps):
        first, _ = feature_view(x, rng, recipe["feature_drop"])
        second, _ = feature_view(x, rng, recipe["feature_drop"])
        optimizer.zero_grad(set_to_none=True)
        loss = cca_loss(encoder(first), encoder(second), decorrelation_weight=recipe["decorrelation_weight"])
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite attribute initialization loss")
        loss.backward()
        optimizer.step()
    return {name: value.cpu() for name, value in encoder.state_dict().items()}
