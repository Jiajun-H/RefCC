"""Normalized graph operators and polynomial message passing."""
import torch
from torch import nn


class PolynomialPropagation(nn.Module):
    def __init__(self, degree, alpha):
        super().__init__()
        self.degree = degree
        values = [alpha * (1 - alpha) ** k for k in range(degree + 1)]
        values[-1] = (1 - alpha) ** degree
        self.coefficients = nn.Parameter(torch.tensor(values))


def graph_operators(edges, nodes):
    edges = edges[:, edges[0] != edges[1]]
    loops = torch.arange(nodes, device=edges.device).repeat(2, 1)
    return {"looped": adjacency(edges, nodes, self_loops=True),
            "edges_with_loops": torch.cat((edges, loops), dim=1)}


def adjacency(edges, nodes, *, self_loops):
    edges = edges[:, edges[0] != edges[1]]
    if self_loops:
        loops = torch.arange(nodes, device=edges.device).repeat(2, 1)
        edges = torch.cat((edges, loops), dim=1)
    degree = torch.bincount(edges[0], minlength=nodes).float()
    inverse = degree.clamp_min(1).rsqrt()
    return torch.sparse_coo_tensor(edges, inverse[edges[0]]*inverse[edges[1]],
                                    (nodes,nodes), check_invariants=True).coalesce()


def chunked_power_diagonals(ops, degree=10, chunk=64):
    s = ops['looped'].coalesce()
    n = s.shape[0]
    diags = [torch.ones(n, device=s.device, dtype=s.dtype)] + [torch.empty(n, device=s.device, dtype=s.dtype) for _ in range(degree)]
    for first in range(0, n, chunk):
        ids = torch.arange(first, min(first + chunk, n), device=s.device)
        cols = torch.arange(len(ids), device=s.device)
        cur = torch.zeros((n, len(ids)), device=s.device, dtype=s.dtype)
        cur[ids, cols] = 1
        for k in range(1, degree + 1):
            cur = torch.sparse.mm(s, cur)
            diags[k][ids] = cur[ids, cols]
    return diags


def propagate(prop, h, ops, diags, detach_diag=True):
    coeff = prop.coefficients
    out = torch.zeros_like(h)
    cur = h
    for k in range(1, prop.degree + 1):
        cur = torch.sparse.mm(ops['looped'], cur)
        if detach_diag:
            d_k = diags[k][:, None]
            h_diag = d_k * h
            h_off = cur - h_diag
            out = out + coeff[k] * h_off + coeff[k].detach() * h_diag
        else:
            out = out + coeff[k] * cur
    return out


def dense_power_diagonals(ops, degree=10):
    s = ops['looped'].coalesce()
    n = s.shape[0]
    eye = torch.eye(n, device=s.device, dtype=s.dtype)
    diags = [torch.ones(n, device=s.device, dtype=s.dtype)]
    cur = eye
    for _ in range(1, degree + 1):
        cur = torch.sparse.mm(s, cur)
        diags.append(cur.diagonal().clone())
    return diags
