"""Gaussian conditional posterior of internal-node traits given tip traits (Prop. 3.2 of the paper)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

from .covariance import cross_cov_internal_tip, phylo_covariance_matrix, self_var_internal
from .tree import LoadedTree, assign_node_names


@dataclass(frozen=True)
class PosteriorResult:
    node_names: List[str]    # internal nodes in preorder
    Y_mean: torch.Tensor     # [n_internal, K] posterior means
    V_post: torch.Tensor     # [n_internal] posterior variance (shared by all K coordinates)


def posterior_internal_nodes(loaded: LoadedTree, *, tip_labels: List[str], Y_tips: torch.Tensor,
                             evo_model: str = "bm", evo_param: float = 0.0, nugget: float = 1e-3,
                             eps: float = 1e-10) -> PosteriorResult:
    """mean_u = c_u^T (C_LL + nugget I)^-1 Y_L,  var_u = C_uu - c_u^T (C_LL + nugget I)^-1 c_u."""
    if Y_tips.ndim != 2 or int(Y_tips.shape[0]) != len(tip_labels):
        raise ValueError("Y_tips must be [n_tips, K] aligned with tip_labels")
    tree, depth, cbn = loaded.tree, loaded.depth_by_clade, loaded.clade_by_name
    n = len(tip_labels)

    C_TT = phylo_covariance_matrix(loaded, tip_labels=tip_labels, model=evo_model, param=evo_param)
    C_TT = C_TT.to(torch.float64) + torch.eye(n, dtype=torch.float64) * float(max(nugget, 0.0) + eps)
    A = torch.linalg.solve(C_TT, Y_tips.detach().cpu().to(torch.float64))  # [n, K]

    names = assign_node_names(loaded)
    internal = list(tree.get_nonterminals(order="preorder"))
    means, variances = [], []
    for clade in internal:
        c = torch.tensor([cross_cov_internal_tip(clade, cbn[t], tree=tree, depth=depth,
                                                 evo_model=evo_model, evo_param=evo_param)
                          for t in tip_labels], dtype=torch.float64)
        mean = (c.unsqueeze(0) @ A).squeeze(0)
        C_uu = self_var_internal(clade, depth=depth, evo_model=evo_model, evo_param=evo_param)
        sol = torch.linalg.solve(C_TT, c.unsqueeze(1)).squeeze(1)
        v = float(C_uu - (c * sol).sum().item())
        if -1e-6 < v < 0:
            v = 0.0
        variances.append(v)
        means.append(mean.to(torch.float32))
    return PosteriorResult(node_names=[names[id(c)] for c in internal],
                           Y_mean=torch.stack(means, dim=0).contiguous(),
                           V_post=torch.tensor(variances, dtype=torch.float32))
