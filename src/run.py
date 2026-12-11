"""Stage driver: encode clips -> train the trait projection W -> generate ancestral audio.
Usage: python -m src.run --config config.yaml --stage [encode|train|generate|all] [--force]"""
from __future__ import annotations

import argparse
import os

import torch

from src.asr import (decode_ancestors, encode_clips, fit_trait, load_latents, load_linear_trait,
                     reconstruct_ancestors, save_latents, write_family_dirs)
from src.phylo import load_tree
from src.utils.config import add_config_args, load_config, write_json
from src.utils.species import load_species

STAGES = ("encode", "train", "generate", "all")


def _device(cfg) -> torch.device:
    gpu = cfg.get("output", {}).get("gpu")
    if gpu is not None and str(gpu) != "":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _check_tips(loaded, latents) -> None:
    have = set(latents.tip_labels)
    missing = [t for t in loaded.tip_labels if t not in have]
    extra = sorted(have - set(loaded.tip_labels))
    if extra:
        print(f"  [warn] clips for species not in the tree are ignored: {extra}")
    if missing:
        raise RuntimeError(f"tree tips without clips: {missing}")


def stage_encode(cfg, device, work: str, force: bool) -> str:
    out = os.path.join(work, "latents.pt")
    if os.path.isfile(out) and not force:
        print(f"[encode] {out} exists, skipping (use --force to redo)")
        return out
    ds = cfg["dataset"]
    rows = load_species(ds["species"])
    latents = encode_clips(clips_dir=ds["clips_dir"], species_rows=rows, weights_path=cfg["pretrained"]["vae_weights"],
                           device=device, max_clips_per_species=ds.get("max_clips_per_species"))
    save_latents(out, latents, meta={"clips_dir": ds["clips_dir"], "species": ds["species"]})
    print(f"[encode] saved {out}")
    return out


def stage_train(cfg, device, work: str, force: bool) -> str:
    out = os.path.join(work, "trait_W.pt")
    if os.path.isfile(out) and not force:
        print(f"[train] {out} exists, skipping (use --force to redo)")
        return out
    ds, t = cfg["dataset"], cfg["trait"]
    rows = load_species(ds["species"])
    latents = load_latents(os.path.join(work, "latents.pt"), rows)
    loaded = load_tree(ds["tree"])
    _check_tips(loaded, latents)
    payload = fit_trait(latents, loaded, dim=int(t["dim"]), steps=int(t["steps"]), lr=float(t["lr"]),
                        init_std=float(t.get("init_std", 0.05)), chol_eps=float(t.get("chol_eps", 1e-6)),
                        trim_alpha=float(t["trim_alpha"]), seed=int(t.get("seed", 0)), device=device)
    torch.save(payload, out)
    write_json(os.path.join(work, "trait_W.json"),
               {k: payload[k] for k in ("tips", "config", "train", "metrics", "baseline_raw_latent")})
    m = payload["metrics"]
    print(f"[train] K={t['dim']}  Pearson r(tree, dist^2)={m['pearson_r_tree_vs_dist2']:.3f}  "
          f"Spearman rho(tree, dist)={m['spearman_rho_tree_vs_dist']:.3f}  (raw latent rho="
          f"{payload['baseline_raw_latent']['spearman_rho_tree_vs_dist']:.3f})")
    print(f"[train] saved {out}")
    return out


def stage_generate(cfg, device, work: str) -> str:
    ds, a = cfg["dataset"], cfg["asr"]
    rows = load_species(ds["species"])
    latents = load_latents(os.path.join(work, "latents.pt"), rows)
    loaded = load_tree(ds["tree"])
    _check_tips(loaded, latents)
    w_model = load_linear_trait(os.path.join(work, "trait_W.pt"))

    res = reconstruct_ancestors(latents=latents, w_model=w_model, loaded=loaded,
                                trim_alpha=float(cfg["trait"]["trim_alpha"]),
                                evo_model=str(a.get("evo_model", "bm")), evo_param=float(a.get("evo_param", 0.0)),
                                nugget=float(a["nugget"]), n_samples=int(a["n_samples"]),
                                temperature=float(a["temperature"]), residual_gamma=float(a["residual_gamma"]),
                                anchor=str(a.get("anchor", "nn_trait")), seed=int(a.get("seed", 0)),
                                residual_seed=int(a.get("residual_seed", 42)))
    asr_dir = os.path.join(work, "asr")
    os.makedirs(asr_dir, exist_ok=True)
    torch.save(res, os.path.join(asr_dir, "ancestral_latents.pt"))
    write_json(os.path.join(asr_dir, "summary.json"),
               {"asr": a, "trait_dim": w_model.dim_out, "n_internal": len(res["node_names"]),
                "n_outputs": len(res["names"]), "internal_nodes": res["node_names"], "tips": res["tip_labels"]})
    print(f"[generate] {len(res['node_names'])} internal nodes x {a['n_samples']} samples -> {asr_dir}")

    if a.get("decode", True):
        Z = res["X_anc"].reshape(int(res["X_anc"].shape[0]), 20, -1).contiguous()
        paths = decode_ancestors(node_names=res["names"], Z_anc=Z, weights_path=cfg["pretrained"]["vae_weights"],
                                 vocoder_dir=cfg["pretrained"]["vocoder_dir"], out_dir=os.path.join(asr_dir, "decoded"),
                                 save_mels=bool(a.get("save_mels", True)), meta={"asr": a}, device=device)
        if a.get("family_dirs", True):
            write_family_dirs(loaded=loaded, wav_dir=paths.wav_dir, out_dir=asr_dir, node_names=res["names"],
                              clip_tips=latents.tip_labels, clip_paths=latents.clip_paths,
                              tip_examples=int(a.get("family_tip_examples", 2)))
        print(f"[generate] audio written to {paths.wav_dir}")
    return asr_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Ancestral sound reconstruction: encode -> train -> generate.")
    add_config_args(p)
    p.add_argument("--stage", default="all", choices=STAGES)
    p.add_argument("--force", action="store_true", help="redo stages whose outputs already exist")
    args = p.parse_args()

    cfg = load_config(args.config, args.set)
    device = _device(cfg)
    work = cfg["output"]["work_dir"]
    os.makedirs(work, exist_ok=True)
    print(f"device: {device}   work_dir: {work}")

    if args.stage in ("encode", "all"):
        stage_encode(cfg, device, work, args.force)
    if args.stage in ("train", "all"):
        stage_train(cfg, device, work, args.force)
    if args.stage in ("generate", "all"):
        stage_generate(cfg, device, work)


if __name__ == "__main__":
    main()
