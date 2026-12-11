"""Phylogenetic tree loading (NEXUS / Newick via Biopython) and node helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


@dataclass(frozen=True)
class LoadedTree:
    tree: object                        # Bio.Phylo tree
    tip_labels: List[str]               # sorted tip names
    clade_by_name: Dict[str, object]    # tip name -> clade
    depth_by_clade: Dict[int, float]    # id(clade) -> root-to-node distance


def _safe_branch_length(x: Optional[float], eps: float = 1e-8) -> float:
    if x is None or x <= 0:
        return eps
    return float(x)


def load_tree(tree_path: str, *, midpoint_root: bool = True) -> LoadedTree:
    """Read a .nex/.nexus or Newick tree; unrooted trees are midpoint rooted."""
    from Bio import Phylo

    fmt = "nexus" if tree_path.lower().endswith((".nex", ".nexus")) else "newick"
    tree = Phylo.read(tree_path, fmt)
    if midpoint_root and not getattr(tree, "rooted", False):
        try:
            tree.root_at_midpoint()
            tree.rooted = True
        except Exception:
            pass

    clade_by_name: Dict[str, object] = {}
    tip_labels: List[str] = []
    for tip in tree.get_terminals():
        name = getattr(tip, "name", None)
        if name:
            tip_labels.append(name)
            clade_by_name[name] = tip

    depth_by_clade: Dict[int, float] = {}

    def dfs(clade, depth: float) -> None:
        depth_by_clade[id(clade)] = depth
        for child in getattr(clade, "clades", []) or []:
            dfs(child, depth + _safe_branch_length(getattr(child, "branch_length", None)))

    dfs(tree.root, 0.0)
    return LoadedTree(tree=tree, tip_labels=sorted(tip_labels), clade_by_name=clade_by_name,
                      depth_by_clade=depth_by_clade)


def assign_node_names(loaded: LoadedTree) -> Dict[int, str]:
    """Tips keep their names; unnamed internal nodes become Internal001, ... in preorder."""
    tree = loaded.tree
    names: Dict[int, str] = {}
    for tip in tree.get_terminals():
        nm = getattr(tip, "name", None)
        if nm:
            names[id(tip)] = nm
    counter = 1
    for clade in tree.get_nonterminals(order="preorder"):
        if id(clade) in names:
            continue
        nm = getattr(clade, "name", None)
        if nm:
            names[id(clade)] = nm
        else:
            names[id(clade)] = f"Internal{counter:03d}"
            counter += 1
    if id(tree.root) not in names:
        names[id(tree.root)] = "Root"
    return names


def descendant_tips(clade) -> Set[str]:
    return {str(t.name) for t in clade.get_terminals() if getattr(t, "name", None)}


def pairwise_patristic(loaded: LoadedTree, tip_labels: List[str]) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Patristic distances d_T(s, t) for all unordered tip pairs, with the (i, j) index pairs."""
    tree, cbn = loaded.tree, loaded.clade_by_name
    d, pairs = [], []
    for i in range(len(tip_labels)):
        for j in range(i + 1, len(tip_labels)):
            pairs.append((i, j))
            d.append(float(tree.distance(cbn[tip_labels[i]], cbn[tip_labels[j]])))
    return np.asarray(d, dtype=np.float64), pairs
