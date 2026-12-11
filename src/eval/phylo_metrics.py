"""Phylogenetic plausibility of generated ancestors in BirdNET space (paper Table 1 / Appendix C.1):
tree-embedding correlation, descendant affinity margin, edge monotonicity, nearest-train distance, unique rate."""
from __future__ import annotations

import hashlib
import os
from typing import Dict, List, Set

import numpy as np

from src.phylo.tree import LoadedTree, assign_node_names, descendant_tips

from .birdnet import cos_dist


def compute_metrics(node_embs: Dict[str, np.ndarray], tip_centroids: Dict[str, np.ndarray],
                    loaded: LoadedTree, tip_labels: List[str]) -> Dict:
    """node_embs: {internal node name: embedding} (B samples already averaged)."""
    names = assign_node_names(loaded)
    tree = loaded.tree
    desc_map: Dict[str, Set[str]] = {}
    for cl in tree.get_nonterminals(order="preorder"):
        nm = names.get(id(cl))
        if nm:
            desc_map[nm] = descendant_tips(cl)

    # descendant affinity margin: mean sim to descendant tips minus mean sim to the rest
    n_scored, margins = 0, []
    for nm, emb in node_embs.items():
        ds = desc_map.get(nm.split("__bm")[0], set())
        if not ds:
            continue
        sims = np.array([1.0 - cos_dist(emb, tip_centroids[t]) for t in tip_labels])
        is_desc = np.array([t in ds for t in tip_labels], dtype=bool)
        if is_desc.sum() > 0 and (~is_desc).sum() > 0:
            margins.append(float(sims[is_desc].mean() - sims[~is_desc].mean()))
        n_scored += 1

    # edge monotonicity: at binary nodes the longer branch should be the acoustically farther child
    n_edges = mm = mt = ties = 0
    for par in tree.get_nonterminals(order="preorder"):
        pn = names.get(id(par))
        if not pn or pn not in node_embs:
            continue
        pe = node_embs[pn]
        ci = []
        for ch in getattr(par, "clades", []) or []:
            cn = names.get(id(ch), getattr(ch, "name", None))
            if not cn:
                continue
            ce = node_embs.get(cn, tip_centroids.get(cn))
            if ce is None:
                continue
            bl = float(getattr(ch, "branch_length", None) or 1e-8)
            ci.append((bl, cos_dist(pe, ce)))
            n_edges += 1
        if len(ci) == 2:
            (b1, d1), (b2, d2) = ci
            if abs(b1 - b2) < 1e-10:
                ties += 1
            else:
                mt += 1
                mm += int((b1 > b2) == (d1 > d2))

    # Spearman between pairwise patristic and cosine distances over internal nodes + tips
    id_to_clade = {id(cl): cl for cl in tree.find_clades()}
    name_to_clade = {nm: id_to_clade[cid] for cid, nm in names.items() if cid in id_to_clade}
    all_embs = {nm.split("__bm")[0]: e for nm, e in node_embs.items() if nm.split("__bm")[0] in name_to_clade}
    for t in tip_labels:
        if t in tip_centroids and t in name_to_clade:
            all_embs.setdefault(t, tip_centroids[t])
    keys = sorted(all_embs)
    pw_tree, pw_emb = [], []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            try:
                td = float(tree.distance(name_to_clade[keys[i]], name_to_clade[keys[j]]))
            except Exception:
                continue
            pw_tree.append(td)
            pw_emb.append(cos_dist(all_embs[keys[i]], all_embs[keys[j]]))
    rho, pval = float("nan"), None
    if len(pw_tree) > 2:
        try:
            from scipy.stats import spearmanr

            r, pv = spearmanr(pw_tree, pw_emb)
            rho, pval = float(r), float(pv)
        except Exception:
            a = np.argsort(np.argsort(pw_tree)).astype(float)
            b = np.argsort(np.argsort(pw_emb)).astype(float)
            rho = float(np.corrcoef(a, b)[0, 1])

    return {"tree_emb_rho": rho, "tree_emb_p": pval,
            "desc_affinity_margin": float(np.mean(margins)) if margins else float("nan"),
            "edge_mono": mm / max(mt, 1), "n_internal": n_scored, "n_edges": n_edges,
            "n_pairs": len(pw_tree), "mono_ties": ties}


def nearest_train_distance(node_embs: Dict[str, np.ndarray], train_embs: np.ndarray) -> float:
    """Mean over ancestors of the minimum cosine distance to any real training clip."""
    if not node_embs or train_embs.size == 0:
        return float("nan")
    X = np.stack([node_embs[k].astype(np.float32) for k in sorted(node_embs)], axis=0)
    return float(np.mean(1.0 - np.max(X @ train_embs.T, axis=1)))


def unique_rate(wav_dir: str, base_nodes: List[str]) -> float:
    """Fraction of internal nodes whose (first-sample) waveform is byte-distinct, via MD5."""
    if not wav_dir or not os.path.isdir(wav_dir):
        return float("nan")
    from src.asr.decode import safe_fname

    hashes = []
    for base in base_nodes:
        pick = ""
        for c in (f"{safe_fname(base + '__bm00')}.wav", f"{safe_fname(base)}.wav"):
            if os.path.isfile(os.path.join(wav_dir, c)):
                pick = os.path.join(wav_dir, c)
                break
        if not pick:
            pref = safe_fname(base)
            for fn in sorted(os.listdir(wav_dir)):
                if fn.lower().endswith(".wav") and fn.startswith(pref):
                    pick = os.path.join(wav_dir, fn)
                    break
        if not pick:
            continue
        h = hashlib.md5()
        with open(pick, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        hashes.append(h.hexdigest())
    return float(len(set(hashes)) / len(hashes)) if hashes else float("nan")
