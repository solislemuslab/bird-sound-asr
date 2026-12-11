"""Tree-induced Gaussian covariances: Brownian motion, OU, Pagel's lambda and delta."""
from __future__ import annotations

import math
from typing import List

import torch

from .tree import LoadedTree


def bm_covariance_matrix(loaded: LoadedTree, tip_labels: List[str]) -> torch.Tensor:
    """C_ij = depth(MRCA(i, j)) with unit rate, [n, n]."""
    tree, cbn, depth = loaded.tree, loaded.clade_by_name, loaded.depth_by_clade
    n = len(tip_labels)
    C = torch.zeros((n, n), dtype=torch.float32)
    for i in range(n):
        ci = cbn[tip_labels[i]]
        for j in range(i, n):
            mrca = tree.common_ancestor(ci, cbn[tip_labels[j]])
            C[i, j] = C[j, i] = float(depth.get(id(mrca), 0.0))
    return C


def pagel_lambda_transform(C: torch.Tensor, lam: float) -> torch.Tensor:
    """Scale off-diagonal entries by lambda (1 = BM, 0 = star phylogeny)."""
    if lam < 0:
        raise ValueError("lambda must be >= 0")
    C = C.detach().cpu().to(torch.float32)
    d = torch.diag(C)
    C2 = C * float(lam)
    C2.fill_diagonal_(0.0)
    return C2 + torch.diag(d)


def bm_covariance_matrix_delta(loaded: LoadedTree, *, tip_labels: List[str], delta: float) -> torch.Tensor:
    """Pagel's delta: C_ij = depth(MRCA(i, j)) ** delta."""
    if delta <= 0:
        raise ValueError("delta must be > 0")
    if abs(delta - 1.0) < 1e-12:
        return bm_covariance_matrix(loaded, tip_labels=tip_labels)
    tree, cbn = loaded.tree, loaded.clade_by_name
    depth_t = {k: float(v) ** float(delta) for k, v in loaded.depth_by_clade.items()}
    n = len(tip_labels)
    C = torch.zeros((n, n), dtype=torch.float32)
    for i in range(n):
        ci = cbn[tip_labels[i]]
        for j in range(i, n):
            mrca = tree.common_ancestor(ci, cbn[tip_labels[j]])
            C[i, j] = C[j, i] = float(depth_t.get(id(mrca), 0.0))
    return C


def ou_covariance_matrix(loaded: LoadedTree, *, tip_labels: List[str], alpha: float) -> torch.Tensor:
    """OU with optimum 0 and root fixed at 0:
    Cov(i, j) = (1 - exp(-2 alpha t_a)) / (2 alpha) * exp(-alpha (s_i + s_j)); alpha -> 0 recovers BM."""
    if alpha < 0:
        raise ValueError("alpha must be >= 0")
    if alpha == 0.0:
        return bm_covariance_matrix(loaded, tip_labels=tip_labels)
    tree, cbn, depth = loaded.tree, loaded.clade_by_name, loaded.depth_by_clade
    tip_depth = {t: float(depth.get(id(cbn[t]), 0.0)) for t in tip_labels}
    n = len(tip_labels)
    C = torch.zeros((n, n), dtype=torch.float32)
    inv2a = 1.0 / (2.0 * alpha)
    for i in range(n):
        ci, ti = cbn[tip_labels[i]], tip_depth[tip_labels[i]]
        for j in range(i, n):
            cj, tj = cbn[tip_labels[j]], tip_depth[tip_labels[j]]
            ta = float(depth.get(id(tree.common_ancestor(ci, cj)), 0.0))
            si, sj = max(ti - ta, 0.0), max(tj - ta, 0.0)
            cov = inv2a * (1.0 - math.exp(-2.0 * alpha * ta)) * math.exp(-alpha * (si + sj))
            C[i, j] = C[j, i] = float(cov)
    return C


def phylo_covariance_matrix(loaded: LoadedTree, *, tip_labels: List[str], model: str = "bm",
                            param: float = 0.0) -> torch.Tensor:
    """Tip-tip covariance under bm | ou (param = alpha) | pagel_lambda | pagel_delta."""
    m = str(model).strip().lower()
    if m == "bm":
        return bm_covariance_matrix(loaded, tip_labels=tip_labels)
    if m == "ou":
        return ou_covariance_matrix(loaded, tip_labels=tip_labels, alpha=float(param))
    if m in ("pagel_lambda", "lambda"):
        return pagel_lambda_transform(bm_covariance_matrix(loaded, tip_labels=tip_labels), lam=float(param))
    if m in ("pagel_delta", "delta"):
        return bm_covariance_matrix_delta(loaded, tip_labels=tip_labels, delta=float(param))
    raise ValueError(f"Unknown evolutionary model: {model} (expected bm, ou, pagel_lambda, pagel_delta)")


def cross_cov_internal_tip(clade, tip_clade, *, tree, depth, evo_model: str, evo_param: float) -> float:
    """Cov(internal node, tip) under the same model as the tip-tip covariance."""
    mrca = tree.common_ancestor(clade, tip_clade)
    t_mrca = float(depth.get(id(mrca), 0.0))
    if evo_model == "pagel_lambda":
        return float(evo_param) * t_mrca
    if evo_model == "pagel_delta":
        delta = float(evo_param)
        return t_mrca ** delta if t_mrca > 0 and delta > 0 else 0.0
    if evo_model == "ou":
        alpha = float(evo_param)
        if alpha <= 0:
            return t_mrca
        s_tip = max(float(depth.get(id(tip_clade), 0.0)) - t_mrca, 0.0)
        return (1.0 / (2.0 * alpha)) * (1.0 - math.exp(-2.0 * alpha * t_mrca)) * math.exp(-alpha * s_tip)
    return t_mrca


def self_var_internal(clade, *, depth, evo_model: str, evo_param: float) -> float:
    """Var(internal node) under the same model."""
    t = float(depth.get(id(clade), 0.0))
    if evo_model == "pagel_delta":
        delta = float(evo_param)
        return t ** delta if t > 0 and delta > 0 else 0.0
    if evo_model == "ou":
        alpha = float(evo_param)
        if alpha <= 0:
            return t
        return (1.0 / (2.0 * alpha)) * (1.0 - math.exp(-2.0 * alpha * t))
    return t  # bm and pagel_lambda leave the diagonal unchanged
