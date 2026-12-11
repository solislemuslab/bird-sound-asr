"""BirdNET (V2.4, TFLite) 1024-d embeddings used as the evaluation representation, with an .npz cache."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np


def l2_norm(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return (v / max(float(np.linalg.norm(v)), eps)).astype(np.float32)


def cos_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - np.dot(l2_norm(a), l2_norm(b)))


def init_birdnet(threads: int = 4):
    """Configure birdnet_analyzer for embedding extraction; returns its chunk iterator."""
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        from birdnet_analyzer.analyze.utils import iterate_audio_chunks
        from birdnet_analyzer.utils import ensure_model_exists

        ensure_model_exists()
        import birdnet_analyzer.config as cfg

        cfg.MODEL_PATH = cfg.BIRDNET_MODEL_PATH
        cfg.LABELS_FILE = cfg.BIRDNET_LABELS_FILE
        cfg.SAMPLE_RATE = cfg.BIRDNET_SAMPLE_RATE
        cfg.SIG_LENGTH = cfg.BIRDNET_SIG_LENGTH
        cfg.SIG_OVERLAP = 0.0
        cfg.AUDIO_SPEED = 1.0
        cfg.BANDPASS_FMIN = 0
        cfg.BANDPASS_FMAX = 15000
        cfg.CPU_THREADS = 1
        cfg.TFLITE_THREADS = max(1, int(threads))
        cfg.BATCH_SIZE = 1
        return iterate_audio_chunks
    finally:
        if prev is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev


def embed(path: str, fn, cache: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
    """L2-normalized mean of the per-3 s-chunk embeddings of one file."""
    if path in cache:
        return cache[path]
    try:
        vs = [np.asarray(e, np.float32) for _, _, e in fn(path, embeddings=True)]
        if not vs:
            return None
        v = l2_norm(np.mean(np.stack(vs), axis=0))
        cache[path] = v
        return v
    except Exception:
        return None


def load_cache(path: str) -> Dict[str, np.ndarray]:
    if not path or not os.path.isfile(path):
        return {}
    try:
        d = np.load(path, allow_pickle=True)
        return {str(d["paths"][i]): d["embeddings"][i].astype(np.float32) for i in range(len(d["paths"]))}
    except Exception:
        return {}


def save_cache(path: str, cache: Dict[str, np.ndarray]) -> None:
    if not path or not cache:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ks = sorted(cache)
    np.savez_compressed(path, paths=np.array(ks, dtype=str), embeddings=np.stack([cache[k] for k in ks]))


def _paths_by_tip(tip_labels: List[str], clip_tip_labels: List[str], clip_paths: List[str]) -> Dict[str, List[str]]:
    t2p: Dict[str, List[str]] = {t: [] for t in tip_labels}
    for t, p in zip(clip_tip_labels, clip_paths):
        if t in t2p:
            t2p[t].append(p)
    return t2p


def tip_centroids(tip_labels, clip_tip_labels, clip_paths, fn, cache, max_clips: int = 50) -> Dict[str, np.ndarray]:
    """L2-normalized mean embedding of up to max_clips real clips per species."""
    t2p = _paths_by_tip(tip_labels, clip_tip_labels, clip_paths)
    out = {}
    for t in tip_labels:
        vs = [v for p in t2p[t][:max_clips] if (v := embed(p, fn, cache)) is not None]
        out[t] = l2_norm(np.mean(np.stack(vs), 0)) if vs else np.zeros(1024, np.float32)
    return out


def train_clip_embeddings(tip_labels, clip_tip_labels, clip_paths, fn, cache, max_clips_per_tip: int) -> np.ndarray:
    """[N, 1024] embeddings of up to max_clips_per_tip real clips per species."""
    t2p = _paths_by_tip(tip_labels, clip_tip_labels, clip_paths)
    embs = [v for t in tip_labels for p in t2p[t][: max(1, int(max_clips_per_tip))]
            if (v := embed(p, fn, cache)) is not None]
    return np.stack(embs, axis=0).astype(np.float32) if embs else np.zeros((0, 1024), np.float32)


def train_clip_paths(tip_labels, clip_tip_labels, clip_paths, max_clips_per_tip: int) -> List[str]:
    t2p = _paths_by_tip(tip_labels, clip_tip_labels, clip_paths)
    return [p for t in tip_labels for p in t2p[t][: max(1, int(max_clips_per_tip))]]
