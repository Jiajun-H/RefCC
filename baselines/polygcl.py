"""Sparse matrix operators for the PolyGCL baseline."""
from types import MethodType
import torch
from torch.utils.checkpoint import checkpoint

def sparse_propagate(self, edge_index, *, x, norm, size=None):
    """Exact linear sum_j norm_ji*x_j without an [E,F] message expansion.

    Constants are cached for repeated Chebyshev recurrence steps only. This
    replaces the execution kernel, not graph/filter coefficients or gradients.
    """
    if norm.requires_grad:
        raise ValueError("This backend assumes the author's fixed graph normalization")
    cached = getattr(self, "_linear_sparse_cache", None)
    if cached is None or cached[0] is not edge_index or cached[1] is not norm:
        operator = torch.sparse_coo_tensor(edge_index.flip(0), norm,
                                           (len(x), len(x)), device=x.device,
                                           dtype=x.dtype).coalesce()
        self._linear_sparse_cache = (edge_index, norm, operator)
    return torch.sparse.mm(self._linear_sparse_cache[2], x)


def install_sparse_backend(model):
    model.encoder.prop1.propagate = MethodType(sparse_propagate, model.encoder.prop1)
    model.encoder.prop1.forward = MethodType(checkpointed_filter, model.encoder.prop1)
    model.disc.fn.forward = MethodType(factorized_bilinear, model.disc.fn)
    return model


def factorized_bilinear(self, first, second):
    """h1.T W h2 + b, avoiding the author's batchwise [N,D,D] expansion."""
    return ((first @ self.weight[0]) * second).sum(dim=-1, keepdim=True) + self.bias


def checkpointed_filter(self, x, edge_index, edge_weight=None, highpass=True):
    def forward(value):
        return type(self).forward(self, value, edge_index, edge_weight, highpass)
    if self.training and torch.is_grad_enabled():
        # The author propagation has no random operation or running state.
        # Dropout/BN occur outside this block, and are executed only once.
        return checkpoint(forward, x, use_reentrant=False, preserve_rng_state=False)
    return forward(x)
