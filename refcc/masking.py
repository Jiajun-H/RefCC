"""Feature and node masking for the paired training protocols."""
import torch


def feature_view(x, generator, rate):
    keep = torch.rand(x.shape[1], device=x.device, generator=generator) >= rate
    return x*keep, keep


def node_mask(nodes, rate, generator, device):
    selected = torch.randperm(nodes,device=device,generator=generator)[:max(1,int(nodes*rate))]
    mask = torch.zeros(nodes,dtype=torch.bool,device=device)
    mask[selected] = True
    return mask


def entry_mask(x, generator):
    """Fixed count per row, uniformly ranked by independent random scores."""
    scores = torch.rand(x.shape, dtype=torch.float64, device=x.device, generator=generator)
    columns = scores.topk(x.shape[1]//2, dim=1, sorted=False).indices
    return torch.zeros_like(x, dtype=torch.bool).scatter_(1, columns, True)
