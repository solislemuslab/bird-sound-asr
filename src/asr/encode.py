"""Encode: 5 s clips -> flattened VAE latents x = vec(E_vae(a)) in R^3120, labelled by tree tip."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from tqdm import tqdm

from src.utils.species import folder_to_tip, guess_tip_from_folder, tips
from src.vae import MelNet, load_audio, load_pretrained

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg")


@dataclass(frozen=True)
class ClipLatents:
    X: torch.Tensor          # [N, 3120]
    tip_labels: List[str]    # tree tip of each clip
    clip_paths: List[str]


def scan_clips(clips_dir: str, species_rows: List[dict]) -> List[Tuple[str, str]]:
    """(path, tip) for every audio file whose folder maps to a tip in the species table."""
    if not os.path.isdir(clips_dir):
        raise FileNotFoundError(f"clips directory not found: {clips_dir}")
    f2t, known = folder_to_tip(species_rows), set(tips(species_rows))
    items: List[Tuple[str, str]] = []
    for folder in sorted(os.listdir(clips_dir)):
        d = os.path.join(clips_dir, folder)
        if not os.path.isdir(d) or folder.startswith("."):
            continue
        tip = f2t.get(folder) or guess_tip_from_folder(folder)
        if tip not in known:
            print(f"  skipping folder not in the species table: {folder}")
            continue
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(AUDIO_EXTS) and not fn.startswith("."):
                items.append((os.path.join(d, fn), tip))
    return items


def encode_clips(*, clips_dir: str, species_rows: List[dict], weights_path: str, device: torch.device,
                 max_clips_per_species: Optional[int] = None, target_duration: float = 5.0,
                 sample_rate: int = 16000) -> ClipLatents:
    """Posterior mode of the frozen VAE for every clip, flattened [20, 156] -> [3120]."""
    items = scan_clips(clips_dir, species_rows)
    model = load_pretrained(weights_path, device)
    mel_net = MelNet(sample_rate=sample_rate)
    seen: Dict[str, int] = {}
    rows, labels, paths = [], [], []
    with torch.no_grad():
        for path, tip in tqdm(items, desc="Encoding clips"):
            if max_clips_per_species is not None:
                if seen.get(tip, 0) >= int(max_clips_per_species):
                    continue
                seen[tip] = seen.get(tip, 0) + 1
            audio = load_audio(path, target_sr=sample_rate, target_duration=target_duration)
            mel = mel_net(audio).squeeze(0)      # [80, T]
            if mel.shape[-1] % 2 != 0:           # even length for the stride-2 encoder
                mel = mel[:, :-1]
            z = model.encode(mel.unsqueeze(0).to(device)).mode().squeeze(0)  # [20, 156]
            rows.append(z.reshape(-1).cpu().contiguous())
            labels.append(tip)
            paths.append(path)
    if not rows:
        raise RuntimeError(f"no clips encoded under {clips_dir}")
    counts = {t: labels.count(t) for t in sorted(set(labels))}
    print(f"  encoded {len(rows)} clips from {len(counts)} species")
    for t, c in counts.items():
        print(f"    {t:32s} {c}")
    return ClipLatents(X=torch.stack(rows, dim=0).contiguous(), tip_labels=labels, clip_paths=paths)


def save_latents(path: str, latents: ClipLatents, meta: Optional[dict] = None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"X": latents.X, "tip_labels": latents.tip_labels, "clip_paths": latents.clip_paths,
                "meta": meta or {}}, path)


def load_latents(path: str, species_rows: Optional[List[dict]] = None) -> ClipLatents:
    """Reads {X, tip_labels, clip_paths}; also accepts the older {latents, species, files} layout."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    if "X" in d:
        return ClipLatents(X=d["X"], tip_labels=list(d["tip_labels"]), clip_paths=list(d["clip_paths"]))
    f2t = folder_to_tip(species_rows) if species_rows else {}
    labels = [f2t.get(s) or guess_tip_from_folder(s) or s for s in d["species"]]
    return ClipLatents(X=d["latents"], tip_labels=labels, clip_paths=list(d.get("files", [""] * len(labels))))
