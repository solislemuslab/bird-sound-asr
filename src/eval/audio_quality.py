"""Audio quality of generated ancestors (paper Table 2 / Appendix C.2): VAE cycle similarity,
Frechet audio distance in BirdNET / PANNs / CLAP embedding spaces, and silence fraction."""
from __future__ import annotations

import os
from typing import List

import numpy as np
import torch

from src.vae import AutoencoderKL1D, MelNet, load_audio

CLAP_SR, CLAP_DIM = 48000, 512
PANN_SR, PANN_DIM = 32000, 2048


def cycle_sim(wav_paths: List[str], *, vae: AutoencoderKL1D, mel_net: MelNet, device: torch.device,
              target_sr: int = 16000, target_duration: float = 5.0) -> float:
    """Mean cosine similarity between a clip's mel and its VAE encode-decode reconstruction."""
    sims = []
    with torch.no_grad():
        for wp in wav_paths:
            if not os.path.isfile(wp):
                continue
            try:
                mel = mel_net(load_audio(wp, target_sr=target_sr, target_duration=target_duration)).to(device)
                if mel.shape[-1] % 2 != 0:
                    mel = mel[:, :, :-1]
                recon = vae.decode(vae.encode(mel).mode())
                a, b = mel.reshape(-1).float(), recon.reshape(-1).float()
                sims.append(float(torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()))
            except Exception:
                continue
    return float(np.mean(sims)) if sims else float("nan")


def frechet_distance(mu1, sigma1, mu2, sigma2) -> float:
    from scipy.linalg import sqrtm

    diff = mu1 - mu2
    covmean, _ = sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))


def fad(A: np.ndarray, T: np.ndarray) -> float:
    """Frechet distance between generated embeddings A [Na, d] and reference embeddings T [Nt, d]."""
    A, T = np.asarray(A, dtype=np.float32), np.asarray(T, dtype=np.float32)
    if A.ndim != 2 or T.ndim != 2 or A.shape[0] < 2 or T.shape[0] < 2:
        return float("nan")
    return frechet_distance(A.mean(axis=0), np.cov(A, rowvar=False), T.mean(axis=0), np.cov(T, rowvar=False))


def load_wav_no_norm(path: str, *, target_sr: int, target_duration: float) -> np.ndarray:
    """Mono float32 at target_sr, padded / trimmed to target_duration, without peak normalization."""
    import librosa
    import soundfile as sf

    y, sr = sf.read(path, dtype="float32", always_2d=False)
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=-1).astype(np.float32)
    if int(sr) != int(target_sr):
        y = librosa.resample(y, orig_sr=int(sr), target_sr=int(target_sr)).astype(np.float32)
    n = int(target_sr * float(target_duration))
    y = y[:n] if y.size > n else np.pad(y, (0, n - int(y.size)), mode="constant")
    return y.astype(np.float32)


def clap_init(device: torch.device):
    """laion-clap HTSAT-tiny audio encoder (checkpoint auto-downloaded)."""
    import laion_clap

    model = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-tiny")
    model.load_ckpt()
    return model


def clap_embed_paths(wav_paths: List[str], *, model, batch_size: int = 64) -> np.ndarray:
    paths = [p for p in wav_paths if p and os.path.isfile(p)]
    if not paths:
        return np.zeros((0, CLAP_DIM), np.float32)
    embs = []
    for i in range(0, len(paths), batch_size):
        e = model.get_audio_embedding_from_filelist(x=paths[i:i + batch_size], use_tensor=False)
        embs.append(np.asarray(e, dtype=np.float32))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    embs = np.concatenate(embs, axis=0)
    return embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8)


def pann_init(device: torch.device):
    """PANNs CNN14 audio tagging model (weights auto-downloaded)."""
    from panns_inference import AudioTagging

    return AudioTagging(checkpoint_path=None, device=device)


def pann_embed_paths(wav_paths: List[str], *, model, target_duration: float = 5.0) -> np.ndarray:
    paths = [p for p in wav_paths if p and os.path.isfile(p)]
    if not paths:
        return np.zeros((0, PANN_DIM), np.float32)
    embs = []
    for p in paths:
        y = load_wav_no_norm(p, target_sr=PANN_SR, target_duration=target_duration)
        _, embedding = model.inference(y[np.newaxis, :])
        emb = embedding.squeeze(0).astype(np.float32)
        norm = np.linalg.norm(emb)
        embs.append(emb / norm if norm > 1e-8 else emb)
    return np.stack(embs, axis=0).astype(np.float32)


def silence_fraction(wav_paths: List[str], *, sr: int = 16000, target_duration: float = 5.0,
                     frame: int = 1024, hop: int = 256, silence_db: float = -60.0) -> float:
    """Mean fraction of frames whose RMS falls below silence_db dBFS."""
    thr = float(10.0 ** (float(silence_db) / 20.0))
    fracs = []
    for wp in wav_paths:
        if not os.path.isfile(wp):
            continue
        try:
            y = load_wav_no_norm(wp, target_sr=sr, target_duration=target_duration)
            if y.size == 0:
                continue
            if y.size < frame:
                fracs.append(1.0 if float(np.sqrt(np.mean(y * y))) < thr else 0.0)
                continue
            n_frames = 1 + int((y.size - frame) // hop)
            rms = np.asarray([float(np.sqrt(np.mean(y[i * hop:i * hop + frame] ** 2))) for i in range(n_frames)])
            fracs.append(float(np.mean(rms < thr)))
        except Exception:
            continue
    return float(np.mean(fracs)) if fracs else float("nan")


def collect_wav_paths(wav_dir: str, base_nodes: List[str], prefer_variant: str = "__bm00") -> List[str]:
    """One representative wav per internal node (the first posterior sample when present)."""
    from src.asr.decode import safe_fname

    if not wav_dir or not os.path.isdir(wav_dir):
        return []
    out = []
    for base in base_nodes:
        pick = ""
        for c in (f"{safe_fname(base + prefer_variant)}.wav", f"{safe_fname(base)}.wav"):
            if os.path.isfile(os.path.join(wav_dir, c)):
                pick = os.path.join(wav_dir, c)
                break
        if not pick:
            pref = safe_fname(base)
            for fn in sorted(os.listdir(wav_dir)):
                if fn.lower().endswith(".wav") and fn.startswith(pref):
                    pick = os.path.join(wav_dir, fn)
                    break
        if pick:
            out.append(pick)
    return out
