"""Single-layer graph attention decoder and its nodewise ablation.

Adapted from THUDM/GraphMAE, Copyright (c) 2022 THUDM, MIT License.
See licenses/GraphMAE.txt.
"""
from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _norm(name: str | None, dim: int) -> nn.Module:
    factories = {None: nn.Identity, "layernorm": nn.LayerNorm,
                 "batchnorm": nn.BatchNorm1d}
    if name not in factories:
        raise ValueError(f"Unsupported normalization: {name}")
    return factories[name](dim)


class GATConv(nn.Module):
    """Upstream additive attention, destination softmax, concatenated heads.

    The caller supplies self loops. Parameter names/shapes follow upstream so
    fixed weights can be compared without DGL. No edge-by-feature concatenation
    or dense adjacency is constructed.
    """
    def __init__(self, in_dim: int, out_dim: int, num_heads: int,
                 feat_drop: float = 0, attn_drop: float = 0,
                 negative_slope: float = .2, residual: bool = False,
                 activation: nn.Module | None = None, norm: str | None = None):
        super().__init__()
        self.num_heads, self.out_dim = num_heads, out_dim
        self.fc = nn.Linear(in_dim, out_dim * num_heads, bias=False)
        self.attn_l = nn.Parameter(torch.empty(1, num_heads, out_dim))
        self.attn_r = nn.Parameter(torch.empty(1, num_heads, out_dim))
        self.feat_drop, self.attn_drop = nn.Dropout(feat_drop), nn.Dropout(attn_drop)
        self.negative_slope = negative_slope
        self.bias = nn.Parameter(torch.empty(num_heads * out_dim))
        self.res_fc = (nn.Linear(in_dim, num_heads * out_dim, bias=False)
                       if in_dim != num_heads * out_dim else nn.Identity()) if residual else None
        self.reset_parameters()
        self.activation = activation
        self.norm = _norm(norm, num_heads * out_dim)

    def reset_parameters(self) -> None:
        gain = nn.init.calculate_gain("relu")
        nn.init.xavier_normal_(self.fc.weight, gain=gain)
        nn.init.xavier_normal_(self.attn_l, gain=gain)
        nn.init.xavier_normal_(self.attn_r, gain=gain)
        nn.init.zeros_(self.bias)
        if isinstance(self.res_fc, nn.Linear):
            nn.init.xavier_normal_(self.res_fc.weight, gain=gain)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        src, dst = edge_index
        dropped = self.feat_drop(x)
        z = self.fc(dropped).view(x.shape[0], self.num_heads, self.out_dim)
        left, right = (z * self.attn_l).sum(-1), (z * self.attn_r).sum(-1)
        score = F.leaky_relu(left[src] + right[dst], self.negative_slope)
        index = dst[:, None].expand(-1, self.num_heads)
        maximum = score.new_full((x.shape[0], self.num_heads), -torch.inf)
        maximum.scatter_reduce_(0, index, score.detach(), reduce="amax", include_self=True)
        exp = (score - maximum[dst]).exp()
        denominator = exp.new_zeros((x.shape[0], self.num_heads)).index_add_(0, dst, exp)
        attention = self.attn_drop(exp / denominator[dst])
        result = z.new_zeros(z.shape).index_add_(0, dst, z[src] * attention.unsqueeze(-1))
        result = result.flatten(1) + self.bias
        if self.res_fc is not None:
            result = result + self.res_fc(dropped)
        result = self.norm(result)
        return self.activation(result) if self.activation is not None else result


class NodeDecoder(nn.Module):
    def __init__(self, original, drop):
        super().__init__()
        layer = original.layers[0]
        # Reuse the original feature projection/bias: no extra RNG initialization.
        self.fc = deepcopy(layer.fc)
        self.bias = nn.Parameter(layer.bias.detach().clone())
        self.drop = drop

    def forward(self, x, edges):
        return self.fc(F.dropout(x, self.drop, self.training)) + self.bias
