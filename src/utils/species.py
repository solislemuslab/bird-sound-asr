"""Species tables: one YAML per dataset mapping clip folders to phylogenetic tree tips."""
from __future__ import annotations

import re
from typing import Dict, List, Optional

import yaml

_CLIPCOUNT_RE = re.compile(r"\b\d+\s+clips\b", flags=re.IGNORECASE)
_GENUS_FIXES = {"tyranuss": "Tyrannus"}  # typo in one Dataset 1 folder name


def load_species(path: str) -> List[dict]:
    """Rows with keys xc (Xeno-Canto name), folder (clip folder), tip (tree tip), label."""
    with open(path) as f:
        rows = yaml.safe_load(f)["species"]
    for r in rows:
        r.setdefault("tip", r["folder"])
        r.setdefault("label", r["tip"])
    return rows


def folder_to_tip(rows: List[dict]) -> Dict[str, str]:
    return {r["folder"]: r["tip"] for r in rows}


def tips(rows: List[dict]) -> List[str]:
    return sorted({r["tip"] for r in rows})


def guess_tip_from_folder(folder: str) -> Optional[str]:
    """Fallback for folders not in the table: last two words read as 'Genus species'."""
    parts = _CLIPCOUNT_RE.sub("", folder).split()
    if len(parts) < 2:
        return None
    genus, species = parts[-2], parts[-1]
    genus = _GENUS_FIXES.get(genus.lower(), genus[0].upper() + genus[1:].lower())
    return f"{genus}_{species.lower()}"
