"""Masked reconstruction, covariance initialization, and latent targets."""
import math

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .masking import entry_mask, node_mask
from .propagation import propagate


def sce_loss(x: Tensor, y: Tensor, alpha: float = 3) -> Tensor:
    """Upstream scaled cosine error (normalization epsilon is PyTorch's 1e-12)."""
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)
    return (1 - (x * y).sum(dim=-1)).pow(alpha).mean()


def cca_loss(first: Tensor, second: Tensor, *, decorrelation_weight: float = 1e-3) -> Tensor:
    """CCA-SSG: -tr(C12) + lambda (||I-C11||F²+||I-C22||F²).

    Standardization uses sample SD (correction=1), matching CCA-SSG's
    torch.std convention; covariance divides by N. Constant columns are
    zero after standardization and have finite decorrelation penalties.
    """
    if first.shape != second.shape or first.ndim != 2 or first.shape[0] < 2:
        raise ValueError("CCA views must have matching [N,D] shapes with N >= 2")
    if not math.isfinite(decorrelation_weight) or decorrelation_weight < 0:
        raise ValueError("decorrelation_weight must be finite and nonnegative")
    eps = torch.finfo(first.dtype).eps
    first = (first - first.mean(0)) / first.std(0, correction=1).clamp_min(eps)
    second = (second - second.mean(0)) / second.std(0, correction=1).clamp_min(eps)
    n, width = first.shape
    c11, c22 = first.T @ first / n, second.T @ second / n
    identity = torch.eye(width, dtype=first.dtype, device=first.device)
    invariance = -(first * second).sum() / n
    decorrelation = (identity - c11).square().sum() + (identity - c22).square().sum()
    return invariance + decorrelation_weight * decorrelation


def hidden_sce(prediction, hidden_target, mask, valid, gamma):
    if not valid.any():
        return prediction.sum() * 0
    return sce_loss(prediction.masked_fill(~mask, 0)[valid], hidden_target[valid], gamma)


def correction_loss(model, x, ops, diags, rng, entry_rng, recipe, *, gamma_override=None):
    if gamma_override not in (None, 0, 1):
        raise ValueError("gamma_override must be None, 0 or 1")
    scale = 1.0 / (1.0 - recipe["remask_rate"])
    def run_decoder(inp):
        return model.decoder(inp, ops["edges_with_loops"])

    # Consume the protocol's initial row draw before the three remasks.
    node_mask(len(x), recipe['mask_rate'], rng, x.device)
    remasks = [node_mask(len(x), recipe['remask_rate'], rng, x.device) for _ in range(recipe['num_remasking'])]
    mask = entry_mask(x, entry_rng)
    x_masked = torch.where(mask, model.enc_mask_token.to(x.dtype), x)

    e = model.online.encoder(x_masked)
    g_full = propagate(model.online.propagator, e, ops, diags, detach_diag=True)
    encoded = torch.cat((e, g_full), dim=1)

    W_E = model.encoder_to_decoder.weight[:, :128]
    W_G = model.encoder_to_decoder.weight[:, 128:]
    bridged_E = F.linear(e, W_E)

    rho_t = float((g_full.square().mean() / e.square().mean().clamp_min(1e-12)).item())
    gamma_t = min(1.0, rho_t ** 2) if gamma_override is None else float(gamma_override)
    hidden_target = x.masked_fill(~mask, 0)
    valid = hidden_target.square().sum(1) > 0

    rec_losses = []
    for remask in remasks:
        e_vis = torch.where(remask[:, None], torch.zeros_like(e), e) * scale
        g_rem = propagate(model.online.propagator, e_vis, ops, diags, detach_diag=True)
        bridged_G = F.linear(g_rem, W_G)

        # Base prediction from ego branch (remask masked by token)
        dec_in_E = torch.where(remask[:, None], model.dec_mask_token.to(x.dtype), bridged_E)
        pred_E = checkpoint(run_decoder, dec_in_E, use_reentrant=False)

        # Graph residual prediction from echo-free G_rem
        dec_in_G_full = bridged_G
        dec_in_G_det = bridged_G.detach()
        pred_G_det = checkpoint(run_decoder, dec_in_G_det, use_reentrant=False)
        pred_G_full = checkpoint(run_decoder, dec_in_G_full, use_reentrant=False)
        pred_G_mix = torch.where(remask[:, None], pred_G_full, gamma_t * pred_G_full + (1.0 - gamma_t) * pred_G_det)
        pred_G = pred_G_full.detach() + (pred_G_mix - pred_G_mix.detach())

        pred_res = pred_E.detach() + pred_G

        loss_E = hidden_sce(pred_E, hidden_target, mask, valid, recipe['sce_gamma'])
        loss_res = hidden_sce(pred_res, hidden_target, mask, valid, recipe['sce_gamma'])
        rec_losses.append(0.5 * (loss_E + loss_res))

    reconstruction = sum(rec_losses)

    # Latent prediction loss
    latent_prediction = model.predictor(model.projector(encoded))
    with torch.no_grad():
        t_e = model.target.encoder(x)
        t_g = propagate(model.target.propagator, t_e, ops, diags, detach_diag=False)
        latent_target = model.target_projector(torch.cat((t_e, t_g), dim=1))

    latent = sce_loss(latent_prediction, latent_target, recipe['latent_gamma'])
    total = reconstruction + recipe['latent_weight'] * latent

    return total, {"reconstruction_loss": float(reconstruction.detach()), "latent_loss": float(latent.detach())}


def propagation(model, h, ops, diags, variant, *, teacher=False):
    if variant == 'no_propagation':
        return h
    encoder = model.target if teacher else model.online
    return propagate(encoder.propagator, h, ops, diags, detach_diag=not teacher)


def ablation_loss(model, x, ops, diags, rng, entry_rng, recipe, variant):
    # Consume the same initial row draw as in the full model.
    node_mask(len(x), recipe['mask_rate'], rng, x.device)
    remasks = [node_mask(len(x), recipe['remask_rate'], rng, x.device)
               for _ in range(recipe['num_remasking'])]
    if variant == 'no_remask':
        remasks = [torch.zeros_like(r) for r in remasks]
    mask = entry_mask(x, entry_rng)
    e = model.online.encoder(torch.where(mask, model.enc_mask_token.to(x.dtype), x))
    g = propagation(model, e, ops, diags, variant)
    encoded = torch.cat((e, g), 1)
    we, wg = model.encoder_to_decoder.weight.split(e.shape[1], dim=1)
    be = F.linear(e, we)
    gamma = min(1., float((g.square().mean() / e.square().mean().clamp_min(1e-12)).item()) ** 2)
    target = x.masked_fill(~mask, 0)
    valid = target.square().sum(1) > 0
    scale = 1. if variant == 'no_remask' else 1. / (1. - recipe['remask_rate'])

    def decode(inp):
        return checkpoint(model.decoder, inp, ops['edges_with_loops'], use_reentrant=False)

    rec = []
    for r in remasks:
        visible = torch.where(r[:, None], torch.zeros_like(e), e) * scale
        bg = F.linear(propagation(model, visible, ops, diags, variant), wg)
        pe = decode(torch.where(r[:, None], model.dec_mask_token.to(x.dtype), be))
        if variant == 'direct_fusion':
            ego = torch.where(r[:, None], model.dec_mask_token.to(x.dtype), be.detach())
            detached_input, full_input = ego + bg.detach(), ego + bg
        else:
            detached_input, full_input = bg.detach(), bg
        pd = decode(detached_input)
        pf = decode(full_input)
        mix = torch.where(r[:, None], pf, gamma * pf + (1. - gamma) * pd)
        routed = pf.detach() + (mix - mix.detach())
        prediction = routed if variant == 'direct_fusion' else pe.detach() + routed
        rec.append(.5 * (hidden_sce(pe, target, mask, valid, recipe['sce_gamma']) +
                         hidden_sce(prediction, target, mask, valid, recipe['sce_gamma'])))
    reconstruction = sum(rec)
    if variant == 'no_latent':
        latent = reconstruction.new_zeros(())
    else:
        predicted = model.predictor(model.projector(encoded))
        with torch.no_grad():
            te = model.target.encoder(x)
            tg = propagation(model, te, ops, diags, variant, teacher=True)
            target_z = model.target_projector(torch.cat((te, tg), 1))
        latent = sce_loss(predicted, target_z, recipe['latent_gamma'])
    total = reconstruction + recipe['latent_weight'] * latent
    return total, dict(reconstruction_loss=float(reconstruction.detach()),
                       latent_loss=float(latent.detach()), gamma=gamma,
                       effective_remask_rate=0. if variant == 'no_remask' else recipe['remask_rate'])
