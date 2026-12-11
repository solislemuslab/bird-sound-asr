"""Emit: decode lifted latents with the frozen VAE decoder and vocode with BigVGAN. Optionally writes
one folder per internal node holding the ancestor's audio next to its children's audio."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from typing import Dict, List, Optional

import soundfile as sf
import torch
from tqdm import tqdm

from src.phylo.tree import LoadedTree, assign_node_names
from src.vae import load_pretrained


@dataclass(frozen=True)
class DecodePaths:
    out_dir: str
    wav_dir: str
    mel_dir: str
    meta_path: str


def safe_fname(name: str, max_len: int = 120) -> str:
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in name)[:max_len]


def _save_mel_png(mel: torch.Tensor, path: str, title: Optional[str] = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mel.detach().cpu()
    while m.ndim > 2:
        m = m.squeeze(0)
    plt.figure(figsize=(10, 3))
    plt.imshow(m.numpy(), aspect="auto", origin="lower")
    plt.colorbar()
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def load_vocoder(vocoder_dir: str, device: torch.device):
    from src.vocoder.bigvgan.models import VocoderBigVGAN

    for fn in ("args.yml", "best_netG.pt"):
        if not os.path.isfile(os.path.join(vocoder_dir, fn)):
            raise FileNotFoundError(f"{fn} not found in {vocoder_dir}; see checkpoints/README.md")
    return VocoderBigVGAN(vocoder_dir, device=device)


def decode_ancestors(*, node_names: List[str], Z_anc: torch.Tensor, weights_path: str, vocoder_dir: str,
                     out_dir: str, sample_rate: int = 16000, save_mels: bool = True, mel_only: bool = False,
                     meta: Optional[Dict] = None, device: Optional[torch.device] = None) -> DecodePaths:
    """Z_anc [N, 20, 156] -> out_dir/wav/<node>.wav (+ mel/<node>.png) and metadata.json."""
    if Z_anc.ndim != 3 or len(node_names) != int(Z_anc.shape[0]):
        raise ValueError("Z_anc must be [N, 20, T] with one name per row")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wav_dir, mel_dir = os.path.join(out_dir, "wav"), os.path.join(out_dir, "mel")
    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(mel_dir, exist_ok=True)
    paths = DecodePaths(out_dir=out_dir, wav_dir=wav_dir, mel_dir=mel_dir,
                        meta_path=os.path.join(out_dir, "metadata.json"))

    model = load_pretrained(weights_path, device)
    vocoder = None if mel_only else load_vocoder(vocoder_dir, device)
    written = []
    with torch.no_grad():
        for i, name in tqdm(list(enumerate(node_names)), desc="Decoding ancestors"):
            safe = safe_fname(name)
            mel = model.decode(Z_anc[i].unsqueeze(0).to(device))  # [1, 80, 312]
            wav_path = mel_path = None
            if vocoder is not None:
                wav_path = os.path.join(wav_dir, f"{safe}.wav")
                sf.write(wav_path, vocoder.vocode(mel), sample_rate)
            if save_mels:
                mel_path = os.path.join(mel_dir, f"{safe}.png")
                _save_mel_png(mel, mel_path, title=name)
            written.append({"node": name,
                            "wav": os.path.relpath(wav_path, out_dir) if wav_path else None,
                            "mel_png": os.path.relpath(mel_path, out_dir) if mel_path else None})
    payload = {"n_nodes": len(node_names), "sample_rate": sample_rate, "weights_path": weights_path,
               "vocoder_dir": vocoder_dir, "files": written}
    if meta:
        payload["meta"] = meta
    with open(paths.meta_path, "w") as f:
        json.dump(payload, f, indent=2)
    return paths


def write_family_dirs(*, loaded: LoadedTree, wav_dir: str, out_dir: str, node_names: List[str],
                      clip_tips: List[str], clip_paths: List[str], tip_examples: int = 2,
                      child_variant: str = "bm00") -> str:
    """out_dir/node_families/<node>/{ancestor, children/<child>}: decoded ancestors next to decoded
    internal children (one variant) or real example clips for tip children."""
    names = assign_node_names(loaded)
    root = os.path.join(out_dir, "node_families")
    os.makedirs(root, exist_ok=True)

    children: Dict[str, List[str]] = {}
    for parent in loaded.tree.get_nonterminals(order="preorder"):
        pn = names.get(id(parent))
        if pn:
            children[pn] = [names.get(id(ch), getattr(ch, "name", None)) for ch in parent.clades]
    groups: Dict[str, List[str]] = {}
    for nm in node_names:
        groups.setdefault(nm.split("__bm")[0], []).append(nm)
    tip2paths: Dict[str, List[str]] = {}
    for t, p in zip(clip_tips, clip_paths):
        tip2paths.setdefault(t, []).append(p)

    def _copy(src: str, dst: str) -> None:
        if os.path.isfile(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)

    for base, variants in groups.items():
        anc_dir = os.path.join(root, safe_fname(base), "ancestor")
        os.makedirs(anc_dir, exist_ok=True)
        for v in sorted(variants):
            _copy(os.path.join(wav_dir, f"{safe_fname(v)}.wav"), os.path.join(anc_dir, f"{safe_fname(v)}.wav"))
        for kid in children.get(base, []):
            if not kid:
                continue
            kid_dir = os.path.join(root, safe_fname(base), "children", safe_fname(kid))
            os.makedirs(kid_dir, exist_ok=True)
            if kid in groups:
                for vv in sorted(groups[kid]):
                    if child_variant != "all" and not vv.endswith(f"__{child_variant}"):
                        continue
                    _copy(os.path.join(wav_dir, f"{safe_fname(vv)}.wav"), os.path.join(kid_dir, f"{safe_fname(vv)}.wav"))
            else:
                for i, ep in enumerate(tip2paths.get(kid, [])[: int(tip_examples)]):
                    _copy(ep, os.path.join(kid_dir, f"real_{safe_fname(kid)}_{i:02d}{os.path.splitext(ep)[1]}"))
    print(f"  family folders written: {root} ({len(groups)} nodes)")
    return root
