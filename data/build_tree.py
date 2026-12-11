"""Phylogeny: species list for BirdTree.org and a consensus tree from a BirdTree posterior sample
(modal topology with median branch lengths)."""
from __future__ import annotations

import re
from collections import Counter
from io import StringIO
from pathlib import Path
from typing import List


def write_birdtree_instructions(species_rows: List[dict], tree_dir: Path, *, backbone: str) -> Path:
    """Write the tip list to paste at https://birdtree.org/subsets/ and print the manual steps."""
    tree_dir.mkdir(parents=True, exist_ok=True)
    tips = sorted({r["tip"] for r in species_rows})
    species_file = tree_dir / "birdtree_species_list.txt"
    species_file.write_text("\n".join(tips) + "\n")
    print(f"""
=== Phylogenetic tree from BirdTree.org (Jetz et al. 2012) ===
1. Open https://birdtree.org/subsets/ and paste the species list ({species_file}):
{chr(10).join(tips)}
2. Source of trees: "{backbone}"; number of trees: 1000.
3. Download the NEXUS posterior sample and save it as `download.tree_posterior` in your config.
4. Re-run `bash process_data.sh <config> tree` to build the consensus tree.
""")
    return species_file


def consensus_from_posterior(nexus_path: Path, out_path: Path) -> None:
    """Most frequent topology in the posterior, branch lengths = medians over trees sharing it."""
    import numpy as np
    from Bio import Phylo

    trees = list(Phylo.parse(str(nexus_path), "nexus"))
    print(f"Read {len(trees)} posterior trees")
    if not trees:
        raise RuntimeError(f"no trees found in {nexus_path}")

    def _topology(tree) -> str:
        buf = StringIO()
        Phylo.write(tree, buf, "newick")
        return re.sub(r":[0-9eE.+-]+", "", buf.getvalue().strip())

    counts: Counter = Counter()
    members = {}
    for i, t in enumerate(trees):
        key = _topology(t)
        counts[key] += 1
        members.setdefault(key, []).append(i)
    best, n_best = counts.most_common(1)[0]
    print(f"Most common topology: {n_best}/{len(trees)} trees ({100 * n_best / len(trees):.1f}%), "
          f"{len(counts)} unique topologies")

    if n_best >= 3:
        ref = trees[members[best][0]]
        lengths = {}
        for i in members[best]:
            for clade in trees[i].find_clades():
                cid = tuple(sorted(t.name for t in clade.get_terminals()))
                lengths.setdefault(cid, []).append(clade.branch_length or 0.0)
        for clade in ref.find_clades():
            cid = tuple(sorted(t.name for t in clade.get_terminals()))
            if cid in lengths:
                clade.branch_length = float(np.median(lengths[cid]))
        consensus = ref
    else:
        print("WARNING: no dominant topology, using the first tree")
        consensus = trees[0]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        Phylo.write(consensus, f, "newick")
    saved = Phylo.read(str(out_path), "newick")
    has_bl = all(c.branch_length is not None and c.branch_length > 0 for c in saved.find_clades() if c != saved.root)
    print(f"Consensus tree saved to {out_path}: {len(saved.get_terminals())} tips, "
          f"{len(saved.get_nonterminals())} internal nodes, branch lengths present: {has_bl}")
