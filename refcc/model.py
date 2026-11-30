"""RefCC encoder, attention decoder and momentum target."""
from copy import deepcopy

import torch
from torch import nn

from .decoder import GATConv, NodeDecoder
from .encoder import attribute_encoder
from .propagation import PolynomialPropagation, propagate

VARIANTS = ("refcc", "direct_fusion", "no_propagation", "fixed_propagation",
            "linear_decoder", "no_remask", "no_latent", "gamma_0", "gamma_1")


class Encoder(nn.Module):
    def __init__(self, features, config, anchor):
        super().__init__()
        self.encoder = attribute_encoder(features, config["branch_dim"])
        self.encoder.load_state_dict(anchor)
        self.propagator = PolynomialPropagation(config["degree"], config["gpr_alpha"])


class Decoder(nn.Module):
    def __init__(self, features, width, recipe):
        super().__init__()
        self.layers = nn.ModuleList([GATConv(width, features, 1, recipe["feature_drop"], recipe["attention_drop"])])

    def forward(self, features, edges):
        return self.layers[0](features, edges)


class IdentityPropagation(nn.Module):
    def forward(self, values):
        return values


def expand_projection(layer):
    # The enlarged projection inherits two equal halves. Preserve the RNG stream.
    with torch.random.fork_rng(devices=[]):
        expanded = nn.Linear(2 * layer.in_features, layer.out_features, bias=layer.bias is not None)
    with torch.no_grad():
        expanded.weight.copy_(torch.cat((layer.weight / 2, layer.weight / 2), dim=1))
        if layer.bias is not None:
            expanded.bias.copy_(layer.bias)
    return expanded


class RefCC(nn.Module):
    def __init__(self, features, config, anchor, seed, variant="refcc"):
        super().__init__()
        self.variant = variant
        recipe = config["objective"]
        width = config["branch_dim"]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 200000)
            self.online = Encoder(features, config, anchor)
        self.target = deepcopy(self.online).requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 400000)
            self.projector = nn.Sequential(nn.Linear(width, 256), nn.PReLU(), nn.Linear(256, width))
            self.predictor = nn.Sequential(nn.PReLU(), nn.Linear(width, width))
            self.encoder_to_decoder = nn.Linear(width, width, bias=False)
            self.enc_mask_token = nn.Parameter(torch.empty(1, features))
            self.dec_mask_token = nn.Parameter(torch.empty(1, width))
            nn.init.xavier_normal_(self.enc_mask_token)
            nn.init.xavier_normal_(self.dec_mask_token)
            nn.init.xavier_normal_(self.encoder_to_decoder.weight, gain=1.414)
            self.decoder = Decoder(features, width, recipe)
        self.target_projector = deepcopy(self.projector).requires_grad_(False)
        self.encoder_to_decoder = expand_projection(self.encoder_to_decoder)
        self.projector[0] = expand_projection(self.projector[0])
        self.target_projector[0] = expand_projection(self.target_projector[0])
        self.target_projector.requires_grad_(False)
        if variant == "no_propagation":
            self.online.propagator = IdentityPropagation()
            self.target.propagator = IdentityPropagation()
        elif variant == "fixed_propagation":
            self.online.propagator.coefficients.requires_grad_(False)
        elif variant == "linear_decoder":
            self.decoder = NodeDecoder(self.decoder, recipe["feature_drop"])
        elif variant == "no_latent":
            for name in ("projector", "predictor", "target", "target_projector"):
                delattr(self, name)

    @torch.no_grad()
    def update_target(self, momentum):
        for student, teacher in zip(self.online.parameters(), self.target.parameters()):
            teacher.mul_(momentum).add_(student, alpha=1 - momentum)
        for student, teacher in zip(self.projector.parameters(), self.target_projector.parameters()):
            teacher.mul_(momentum).add_(student, alpha=1 - momentum)

    @torch.no_grad()
    def representations(self, x, operators):
        self.eval()
        attributes = self.online.encoder(x)
        graph = attributes if self.variant == "no_propagation" else propagate(
            self.online.propagator, attributes, operators, None, detach_diag=False)
        return {"E": attributes.cpu(), "G": graph.cpu(), "Z": torch.cat((attributes, graph), dim=1).cpu()}
