"""Anchored inverse lift (Sec. 3.4): choose a real clip latent x0 near the target trait, then
x* = argmin ||x - x0||^2 s.t. W x = y  =  x0 + W^T (y - W x0)."""
from __future__ import annotations

import torch

from .trait import LinearTraitModel, linear_trait_lift


def select_anchor(Y_target: torch.Tensor, *, Z_clip: torch.Tensor, X: torch.Tensor, Y_species: torch.Tensor,
                  clip_species_idx: torch.Tensor, mode: str = "nn_trait") -> torch.Tensor:
    """Basepoints x0 [N, D]: nn_trait = nearest clip in trait space (paper); nn_species = mean latent of
    the nearest species; mean = global mean latent."""
    if mode == "nn_trait":
        d = torch.cdist(Y_target.float(), Z_clip.float())
        return X[torch.topk(d, k=1, largest=False).indices.squeeze(1)]
    if mode == "nn_species":
        near = torch.topk(torch.cdist(Y_target.float(), Y_species.float()), k=1, largest=False).indices
        bases = []
        for i in range(int(Y_target.shape[0])):
            m = clip_species_idx == int(near[i, 0].item())
            bases.append(X[m].mean(dim=0) if int(m.sum()) > 0 else X.mean(dim=0))
        return torch.stack(bases, dim=0)
    if mode == "mean":
        return X.mean(dim=0, keepdim=True)
    raise ValueError(f"unknown anchor mode: {mode} (expected nn_trait, nn_species, mean)")


def anchored_lift(model: LinearTraitModel, Y_target: torch.Tensor, X0: torch.Tensor) -> torch.Tensor:
    return linear_trait_lift(model, Y_target, base_x_raw=X0)
