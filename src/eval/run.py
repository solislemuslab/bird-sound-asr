"""Evaluate generated ancestral audio: phylogenetic plausibility (BirdNET space) and audio quality.
Usage: python -m src.eval.run --config config.yaml --mode [phylo|quality|all] [--run_dir DIR]"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from src.asr import load_latents
from src.phylo import assign_node_names, load_tree
from src.utils.config import add_config_args, load_config, write_json
from src.utils.species import load_species
from src.vae import MelNet, load_pretrained

from . import audio_quality as aq
from . import birdnet as bn
from .phylo_metrics import compute_metrics, nearest_train_distance, unique_rate


def _node_embeddings(wav_dir: str, fn, cache):
    """Average the BirdNET embeddings of the B samples of each internal node."""
    groups = {}
    for f in sorted(os.listdir(wav_dir)):
        if not f.lower().endswith(".wav"):
            continue
        e = bn.embed(os.path.join(wav_dir, f), fn, cache)
        if e is not None:
            groups.setdefault(f[:-4].split("__bm")[0], []).append(e)
    return {b: bn.l2_norm(np.mean(np.stack(vs), 0)) for b, vs in groups.items()}


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate ancestral sound reconstructions.")
    add_config_args(p)
    p.add_argument("--mode", default="all", choices=["phylo", "quality", "all"])
    p.add_argument("--run_dir", default="", help="directory holding decoded/wav (default: <work_dir>/asr)")
    args = p.parse_args()

    cfg = load_config(args.config, args.set)
    ev = cfg.get("eval", {})
    work = cfg["output"]["work_dir"]
    gpu = cfg.get("output", {}).get("gpu")
    if gpu is not None and str(gpu) != "":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = args.run_dir or os.path.join(work, "asr")
    wav_dir = os.path.join(run_dir, "decoded", "wav")
    if not os.path.isdir(wav_dir):
        raise FileNotFoundError(f"no decoded audio at {wav_dir}; run `bash run_asr.sh` first")
    eval_dir = os.path.join(work, "eval")
    os.makedirs(eval_dir, exist_ok=True)

    rows = load_species(cfg["dataset"]["species"])
    loaded = load_tree(cfg["dataset"]["tree"])
    tip_labels = sorted(loaded.tip_labels)
    tip_set = set(tip_labels)
    cl = load_latents(os.path.join(work, "latents.pt"), rows)
    base_nodes = [nm for nm in assign_node_names(loaded).values() if nm not in tip_set]
    max_ref = int(ev.get("max_ref_clips", 50))

    cache_path = os.path.join(eval_dir, "birdnet_cache.npz")
    cache = bn.load_cache(cache_path)
    print("Initializing BirdNET ...")
    fn = bn.init_birdnet(int(ev.get("birdnet_threads", 4)))
    print("Embedding real clips (species centroids) ...")
    tip_cent = bn.tip_centroids(tip_labels, cl.tip_labels, cl.clip_paths, fn, cache, max_ref)
    train_embs = bn.train_clip_embeddings(tip_labels, cl.tip_labels, cl.clip_paths, fn, cache, max_ref)
    print(f"Embedding generated audio in {wav_dir} ...")
    node_embs = _node_embeddings(wav_dir, fn, cache)
    bn.save_cache(cache_path, cache)

    results = {"run_dir": run_dir, "n_internal": len(node_embs), "n_ref_clips": int(train_embs.shape[0])}
    if args.mode in ("phylo", "all"):
        m = compute_metrics(node_embs, tip_cent, loaded, tip_labels)
        internal = {k: v for k, v in node_embs.items() if k not in tip_set}
        m["nearest_train_dist"] = nearest_train_distance(internal, train_embs)
        m["unique_rate"] = unique_rate(wav_dir, base_nodes)
        results["phylo"] = m

    if args.mode in ("quality", "all"):
        wav_paths = aq.collect_wav_paths(wav_dir, base_nodes)
        vae = load_pretrained(cfg["pretrained"]["vae_weights"], device)
        mel_net = MelNet(device=str(device))
        q = {"cycle_sim": aq.cycle_sim(wav_paths, vae=vae, mel_net=mel_net, device=device),
             "fad_bn": aq.fad(np.stack(list(node_embs.values())), train_embs),
             "fad_pann": float("nan"), "fad_clap": float("nan"),
             "silence": aq.silence_fraction(wav_paths), "n_wavs": len(wav_paths)}
        ref_paths = bn.train_clip_paths(tip_labels, cl.tip_labels, cl.clip_paths, max_ref)
        if ev.get("pann", True):
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                pann = aq.pann_init(device)
                q["fad_pann"] = aq.fad(aq.pann_embed_paths(wav_paths, model=pann), aq.pann_embed_paths(ref_paths, model=pann))
            except Exception as e:
                print(f"[warn] PANNs unavailable, skipping FAD-PANN: {e}")
        if ev.get("clap", True):
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                clap = aq.clap_init(device)
                q["fad_clap"] = aq.fad(aq.clap_embed_paths(wav_paths, model=clap), aq.clap_embed_paths(ref_paths, model=clap))
            except Exception as e:
                print(f"[warn] CLAP unavailable, skipping FAD-CLAP: {e}")
        results["quality"] = q

    out = os.path.join(eval_dir, "metrics.json")
    write_json(out, results)
    print("\n" + "=" * 64)
    if "phylo" in results:
        m = results["phylo"]
        print(f"  TreeCorr {m['tree_emb_rho']:.4f}   DescMarg {m['desc_affinity_margin']:.4f}   "
              f"EdgeMono {m['edge_mono']:.4f}   NNDist {m['nearest_train_dist']:.4f}   Unique {m['unique_rate']:.4f}")
    if "quality" in results:
        q = results["quality"]
        print(f"  CycleSim {q['cycle_sim']:.4f}   FAD-BN {q['fad_bn']:.4f}   FAD-PANN {q['fad_pann']:.4f}   "
              f"FAD-CLAP {q['fad_clap']:.4f}   Silence {q['silence']:.4f}")
    print("=" * 64)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
