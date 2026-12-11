"""Prepare a dataset: Xeno-Canto download -> 5 s / 16 kHz clips -> consensus tree.
Usage: python -m data.prepare --config configs/paridae.yaml [--steps download,preprocess,tree] [--dry-run]"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from data.build_tree import consensus_from_posterior, write_birdtree_instructions
from data.download_xc import download_frozen, download_species
from data.preprocess import preprocess_all
from src.utils.config import add_config_args, load_config
from src.utils.species import load_species


def main() -> None:
    p = argparse.ArgumentParser(description="Download, preprocess and build the tree for a species table.")
    add_config_args(p)
    p.add_argument("--steps", default="all", help="comma-separated subset of download,preprocess,tree")
    p.add_argument("--dry-run", action="store_true", help="list what would be downloaded")
    p.add_argument("--species", default="", help="only this species (substring of the Xeno-Canto name)")
    args = p.parse_args()

    cfg = load_config(args.config, args.set)
    ds, dl = cfg["dataset"], cfg.get("download", {})
    steps = {"download", "preprocess", "tree"} if args.steps == "all" else set(args.steps.split(","))
    rows = load_species(ds["species"])
    if args.species:
        rows = [r for r in rows if args.species.lower() in r["xc"].lower()]
    clips_dir = Path(ds["clips_dir"])

    if "download" in steps:
        frozen = dl.get("frozen_ids")
        if frozen and os.path.isfile(frozen):
            print(f"Downloading the frozen recording list {frozen} -> {clips_dir}")
            totals = download_frozen(frozen, clips_dir, only_folders=[r["folder"] for r in rows] if args.species else None,
                                     dry_run=args.dry_run)
        else:
            api_key = os.environ.get("XC_API_KEY", "")
            if not api_key:
                raise SystemExit("Set XC_API_KEY (register at https://xeno-canto.org, key at /account) "
                                 "or point download.frozen_ids at a recording list.")
            print(f"Querying the Xeno-Canto API for {len(rows)} species -> {clips_dir}")
            totals = {}
            for r in rows:
                print(f"[{r['label']}] {r['xc']}")
                totals[r["folder"]] = download_species(
                    r["xc"], clips_dir / r["folder"], max_recordings=int(dl.get("max_per_species", 80)),
                    api_key=api_key, min_quality=dl.get("min_quality", "B"),
                    min_duration=float(dl.get("min_duration", 3.0)),
                    exclude_types=tuple(dl.get("exclude_types", ["alarm", "drumming", "mechanical"])),
                    dry_run=args.dry_run)
        print(f"  downloaded recordings: {sum(totals.values())}")

    if "preprocess" in steps and not args.dry_run:
        preprocess_all(clips_dir, rows, sr=int(dl.get("sample_rate", 16000)), dur=float(dl.get("clip_duration", 5.0)),
                       min_duration=float(dl.get("min_duration", 3.0)), keep_mp3=bool(dl.get("keep_mp3", False)))

    if "tree" in steps:
        out = Path(dl.get("tree_out") or ds["tree"])
        posterior = dl.get("tree_posterior")
        if posterior and os.path.isfile(posterior):
            consensus_from_posterior(Path(posterior), out)
        elif out.is_file():
            print(f"Tree already present: {out} (set download.tree_posterior to rebuild it)")
        else:
            write_birdtree_instructions(rows, out.parent, backbone=dl.get("tree_backbone", "Hackett All Species"))


if __name__ == "__main__":
    main()
