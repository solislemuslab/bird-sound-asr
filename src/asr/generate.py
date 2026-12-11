"""Evolve + lift (Secs. 3.3-3.4): trimmed species traits, Gaussian posterior at every internal node,
B posterior samples at temperature tau, residual perturbation gamma, anchored inverse lift."""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from src.phylo import LoadedTree, PosteriorResult, posterior_internal_nodes

from .lift import anchored_lift, select_anchor
from .trait import LinearTraitModel, linear_trait_transform, trimmed_mean_by_species


def sample_ancestral_traits(Y_species: torch.Tensor, loaded: LoadedTree, tip_labels: List[str], *,
                            evo_model: str = "bm", evo_param: float = 0.0, nugget: float = 1e-3,
                            n_samples: int = 3, temperature: float = 0.6,
                            seed: int = 0) -> Tuple[torch.Tensor, List[str], PosteriorResult]:
    """Standardize tip traits, condition on the tree, draw samples y_u = y_hat_u + tau * sigma_u * eps.
    Returns [B * n_internal, K] rows named '<node>__bm<b>' (or the posterior means when n_samples <= 0)."""
    mu = Y_species.mean(dim=0)
    sd = torch.clamp(Y_species.std(dim=0), min=1e-6)
    post = posterior_internal_nodes(loaded, tip_labels=tip_labels, Y_tips=((Y_species - mu) / sd).cpu(),
                                    evo_model=evo_model, evo_param=evo_param, nugget=nugget)
    Y_mean = post.Y_mean * sd + mu
    node_names = list(post.node_names)
    if n_samples <= 0:
        return Y_mean, node_names, post
    rng = torch.Generator("cpu")
    rng.manual_seed(int(seed))
    stds = torch.sqrt(torch.clamp(post.V_post, min=0.0)).unsqueeze(1)  # [n_internal, 1]
    names, rows = [], []
    for s in range(int(n_samples)):
        Y_s = Y_mean + float(temperature) * stds * torch.randn(Y_mean.shape, generator=rng)
        for i, nm in enumerate(node_names):
            names.append(f"{nm}__bm{s:02d}")
            rows.append(Y_s[i])
    return torch.stack(rows, dim=0).contiguous(), names, post


def residual_perturb(Y_anc: torch.Tensor, *, Z_clip: torch.Tensor, Y_species: torch.Tensor,
                     clip_species_idx: torch.Tensor, gamma: float, seed: int = 42) -> torch.Tensor:
    """y~ = y + gamma * sigma_res * eps, sigma_res = within-species residual std of the clip traits."""
    if gamma <= 0:
        return Y_anc
    rs = (Z_clip - Y_species[clip_species_idx]).std(dim=0)
    rng = torch.Generator("cpu")
    rng.manual_seed(int(seed))
    return Y_anc + float(gamma) * rs.unsqueeze(0) * torch.randn(Y_anc.shape, generator=rng)


def reconstruct_ancestors(*, latents, w_model: LinearTraitModel, loaded: LoadedTree, trim_alpha: float,
                          evo_model: str, evo_param: float, nugget: float, n_samples: int, temperature: float,
                          residual_gamma: float, anchor: str, seed: int, residual_seed: int) -> Dict:
    """Full method: clip traits -> trimmed tip traits -> posterior samples -> residual -> anchored lift."""
    tip_labels = sorted(loaded.tip_labels)
    have = set(latents.tip_labels)
    missing = [t for t in tip_labels if t not in have]
    if missing:
        raise RuntimeError(f"tree tips without encoded clips: {missing}")

    X = latents.X.float()
    Z_clip = linear_trait_transform(w_model, X)                                        # [N, K]
    Y_species = trimmed_mean_by_species(Z_clip, latents.tip_labels, tip_labels=tip_labels, trim_frac=trim_alpha)
    Y_anc, names, post = sample_ancestral_traits(Y_species, loaded, tip_labels, evo_model=evo_model,
                                                 evo_param=evo_param, nugget=nugget, n_samples=n_samples,
                                                 temperature=temperature, seed=seed)
    sp2i = {s: i for i, s in enumerate(tip_labels)}
    csi = torch.tensor([sp2i[t] for t in latents.tip_labels], dtype=torch.long)
    Y_anc = residual_perturb(Y_anc, Z_clip=Z_clip, Y_species=Y_species, clip_species_idx=csi,
                             gamma=residual_gamma, seed=residual_seed)
    X0 = select_anchor(Y_anc, Z_clip=Z_clip, X=X, Y_species=Y_species, clip_species_idx=csi, mode=anchor)
    X_anc = anchored_lift(w_model, Y_anc, X0)
    return {"names": names, "X_anc": X_anc, "Y_anc": Y_anc, "Y_species": Y_species, "tip_labels": tip_labels,
            "node_names": list(post.node_names), "posterior_mean": post.Y_mean, "posterior_var": post.V_post}
