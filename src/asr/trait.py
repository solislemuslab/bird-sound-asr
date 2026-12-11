"""Tree-metric trait space (Sec. 3.2): a row-orthonormal linear projection W in R^{K x D} trained so
that squared trait distances between species means correlate with patristic distances."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.phylo.tree import LoadedTree, pairwise_patristic


@dataclass(frozen=True)
class LinearTraitModel:
    """y = W x (optionally on standardized x = (x - mu) / sd)."""

    W: torch.Tensor  # [K, D], (approximately) orthonormal rows
    x_standardize: bool
    x_mu: Optional[torch.Tensor] = None
    x_sd: Optional[torch.Tensor] = None
    meta: Optional[Dict[str, Any]] = None

    @property
    def dim_in(self) -> int:
        return int(self.W.shape[1])

    @property
    def dim_out(self) -> int:
        return int(self.W.shape[0])


def load_linear_trait(path: str) -> LinearTraitModel:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "W" not in payload:
        raise ValueError(f"Invalid trait payload at: {path}")
    W = payload["W"]
    if not torch.is_tensor(W) or W.ndim != 2:
        raise ValueError("payload['W'] must be a 2D tensor [K, D]")
    x_standardize = bool(int(payload.get("x_standardize", 0)))
    x_mu, x_sd = payload.get("x_mu"), payload.get("x_sd")
    if x_standardize and (not torch.is_tensor(x_mu) or not torch.is_tensor(x_sd)):
        raise ValueError("x_standardize=1 requires x_mu and x_sd tensors in the payload")
    meta = {k: v for k, v in payload.items() if k != "W"}
    return LinearTraitModel(W=W.float(), x_standardize=x_standardize,
                            x_mu=x_mu.float() if torch.is_tensor(x_mu) else None,
                            x_sd=x_sd.float() if torch.is_tensor(x_sd) else None, meta=meta)


def linear_trait_transform(model: LinearTraitModel, X_raw: torch.Tensor) -> torch.Tensor:
    """[N, D] -> [N, K]."""
    X = X_raw.float()
    if model.x_standardize:
        mu = model.x_mu.to(device=X.device, dtype=X.dtype)
        sd = torch.clamp(model.x_sd.to(device=X.device, dtype=X.dtype), min=1e-6)
        X = (X - mu.unsqueeze(0)) / sd.unsqueeze(0)
    return X @ model.W.to(device=X.device, dtype=X.dtype).t()


def linear_trait_lift(model: LinearTraitModel, Y_target: torch.Tensor, *,
                      base_x_raw: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Project the basepoint x0 onto {x : W x = y}:  x* = x0 + W^T (y - W x0)  (Lemma 3.3).
    base_x_raw: [D], [1, D] or [N, D]; None uses x0 = 0 (or x0 = mu when standardizing)."""
    Y = Y_target.float()
    W = model.W.to(device=Y.device, dtype=Y.dtype)
    K, D = int(W.shape[0]), int(W.shape[1])
    if Y.ndim != 2 or int(Y.shape[1]) != K:
        raise ValueError(f"Y_target must be [N, K={K}], got {tuple(Y.shape)}")

    def _basepoint(mu=None, sd=None):
        if base_x_raw is None:
            X0 = torch.zeros((1, D), device=Y.device, dtype=Y.dtype)
        else:
            X0 = base_x_raw.float().to(device=Y.device, dtype=Y.dtype)
            if X0.ndim == 1:
                X0 = X0.unsqueeze(0)
            if mu is not None:
                X0 = (X0 - mu.unsqueeze(0)) / sd.unsqueeze(0)
        if int(X0.shape[0]) == 1:
            X0 = X0.expand(int(Y.shape[0]), -1)
        if tuple(X0.shape) != (int(Y.shape[0]), D):
            raise ValueError(f"base_x_raw must broadcast to [N, D]=({int(Y.shape[0])}, {D}), got {tuple(X0.shape)}")
        return X0

    if model.x_standardize:
        mu = model.x_mu.to(device=Y.device, dtype=Y.dtype)
        sd = torch.clamp(model.x_sd.to(device=Y.device, dtype=Y.dtype), min=1e-6)
        X0 = _basepoint(mu, sd)
        X_std = X0 + (Y - X0 @ W.t()) @ W
        return X_std * sd.unsqueeze(0) + mu.unsqueeze(0)
    X0 = _basepoint()
    return X0 + (Y - X0 @ W.t()) @ W


# ---------------------------------------------------------------------------
# species aggregation (Eq. 5)
# ---------------------------------------------------------------------------

def trimmed_mean_by_species(Z: torch.Tensor, labels_per_clip: List[str], *, tip_labels: List[str],
                            trim_frac: float) -> torch.Tensor:
    """Per species, mean of the (1 - trim_frac) fraction of clips closest to the plain mean. [n_tips, K]."""
    if not (0.0 <= float(trim_frac) < 0.5):
        raise ValueError("trim_frac must be in [0, 0.5)")
    per: Dict[str, List[torch.Tensor]] = {t: [] for t in tip_labels}
    for i, t in enumerate(labels_per_clip):
        if t in per:
            per[t].append(Z[i].detach().cpu())
    Ys = []
    for t in tip_labels:
        if not per[t]:
            raise RuntimeError(f"no clips for tree tip {t}")
        X = torch.stack(per[t], dim=0).float()
        if X.shape[0] <= 2:
            Ys.append(X.mean(dim=0))
            continue
        d = torch.norm(X - X.mean(dim=0, keepdim=True), dim=1)
        k = max(1, int(round(X.shape[0] * (1.0 - float(trim_frac)))))
        Ys.append(X[torch.argsort(d)[:k]].mean(dim=0))
    return torch.stack(Ys, dim=0).contiguous()


# ---------------------------------------------------------------------------
# training (Eqs. 2-3)
# ---------------------------------------------------------------------------

def whiten_rows(A: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """W = L^{-1} A with L L^T = A A^T + eps I, so that W W^T ~= I (Prop. 3.1)."""
    K = int(A.shape[0])
    S = (A @ A.t()).float() + torch.eye(K, device=A.device, dtype=torch.float32) * float(eps)
    L = torch.linalg.cholesky(S)
    return torch.linalg.solve(L, A.float())


def pearson_corr(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    x0, y0 = x.float() - x.float().mean(), y.float() - y.float().mean()
    return torch.mean(x0 * y0) / (torch.sqrt(torch.mean(x0 * x0) * torch.mean(y0 * y0)) + float(eps))


def train_projection(*, diffs: torch.Tensor, t_vec: torch.Tensor, k: int, steps: int, lr: float,
                     init_std: float, chol_eps: float, seed: int, device: torch.device,
                     log_every: int = 200) -> Tuple[torch.Tensor, Dict]:
    """Maximize corr(||W (mu_i - mu_j)||^2, d_T(i, j)) over the free matrix A; returns the best-step W."""
    torch.manual_seed(int(seed))
    D = int(diffs.shape[1])
    A = (torch.randn((int(k), D), device=device, dtype=torch.float32) * float(init_std)).requires_grad_(True)
    opt = torch.optim.Adam([A], lr=float(lr))
    best = {"step": -1, "corr": -1e9}
    best_W = None
    for s in range(int(steps)):
        W = whiten_rows(A, eps=chol_eps)
        Ydiff = diffs @ W.t()
        corr = pearson_corr(torch.sum(Ydiff * Ydiff, dim=1), t_vec)
        opt.zero_grad(set_to_none=True)
        (-corr).backward()
        opt.step()
        c = float(corr.detach().cpu().item())
        if c > float(best["corr"]):
            best = {"step": int(s), "corr": c}
            best_W = W.detach().cpu().clone()
        if log_every > 0 and (s % int(log_every) == 0 or s == int(steps) - 1):
            print(f"[K={k:>3d}] step {s:>5d}/{steps}  corr(tree, dist2)={c:.4f}")
    if best_W is None:
        best_W = whiten_rows(A, eps=chol_eps).detach().cpu().clone()
    return best_W, {"best_step": best["step"], "best_corr_tree_vs_dist2": best["corr"]}


def _spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, Optional[float]]:
    try:
        from scipy.stats import spearmanr

        rho, p = spearmanr(x, y)
        return float(rho), float(p)
    except Exception:
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
        return float(np.corrcoef(rx, ry)[0, 1]), None


def _pairwise_l2(Y: np.ndarray) -> np.ndarray:
    Y = np.asarray(Y, dtype=np.float64)
    n = int(Y.shape[0])
    return np.asarray([float(np.linalg.norm(Y[i] - Y[j])) for i in range(n) for j in range(i + 1, n)])


def pairwise_metrics(*, t: np.ndarray, y: np.ndarray) -> Dict:
    """Pearson / Spearman between tree distances t and trait distances y (and squared y)."""
    t, y = np.asarray(t, dtype=np.float64), np.asarray(y, dtype=np.float64)
    m = np.isfinite(t) & np.isfinite(y)
    if int(np.sum(m)) < 3:
        return {"n_pairs": int(np.sum(m))}
    t2, y2 = t[m], y[m]
    rho, p = _spearman(t2, y2)
    rho_sq, p_sq = _spearman(t2, y2 * y2)
    return {"n_pairs": int(t2.size),
            "pearson_r_tree_vs_dist": float(np.corrcoef(t2, y2)[0, 1]),
            "spearman_rho_tree_vs_dist": rho, "spearman_p_tree_vs_dist": p,
            "pearson_r_tree_vs_dist2": float(np.corrcoef(t2, y2 * y2)[0, 1]),
            "spearman_rho_tree_vs_dist2": rho_sq, "spearman_p_tree_vs_dist2": p_sq}


def fit_trait(latents, loaded: LoadedTree, *, dim: int, steps: int, lr: float, init_std: float,
              chol_eps: float, trim_alpha: float, seed: int, device: torch.device, log_every: int = 200) -> Dict:
    """Train W on trimmed species means of the clip latents; returns the payload saved as trait_W.pt."""
    tree_tips = set(loaded.tip_labels)
    tips = [t for t in sorted(set(latents.tip_labels)) if t in tree_tips]
    if len(tips) < 3:
        raise RuntimeError(f"too few species shared by clips and tree: {len(tips)}")
    if dim > len(tips):
        raise ValueError(f"trait dim {dim} exceeds the number of species {len(tips)}")

    X_species = trimmed_mean_by_species(latents.X.float(), latents.tip_labels, tip_labels=tips, trim_frac=trim_alpha)
    t_np, pairs = pairwise_patristic(loaded, tips)
    diffs = torch.stack([X_species[i] - X_species[j] for i, j in pairs], dim=0).float().to(device)
    t_vec = torch.from_numpy(t_np.astype(np.float32)).to(device)
    baseline = pairwise_metrics(t=t_np, y=_pairwise_l2(X_species.numpy()))

    W, log = train_projection(diffs=diffs, t_vec=t_vec, k=int(dim), steps=int(steps), lr=float(lr),
                              init_std=float(init_std), chol_eps=float(chol_eps), seed=int(seed) + 17 * int(dim),
                              device=device, log_every=log_every)
    metrics = pairwise_metrics(t=t_np, y=_pairwise_l2((X_species @ W.t()).numpy()))
    return {"W": W, "tips": tips, "x_standardize": 0, "x_mu": None, "x_sd": None,
            "config": {"trait_dim": int(dim), "steps": int(steps), "lr": float(lr), "init_std": float(init_std),
                       "chol_eps": float(chol_eps), "trim_alpha": float(trim_alpha), "seed": int(seed)},
            "train": log, "metrics": metrics, "baseline_raw_latent": baseline}
