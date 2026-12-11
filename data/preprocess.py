"""Turn downloaded recordings into the clip format the pipeline expects: mono 16 kHz WAV, exactly 5 s,
keeping the loudest window of longer recordings and zero-padding shorter ones."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import librosa
import numpy as np
import soundfile as sf


def process_file(path: Path, *, sr: int, dur: float, min_duration: float) -> Optional[np.ndarray]:
    try:
        y, _ = librosa.load(str(path), sr=sr, mono=True)
    except Exception as e:
        print(f"    ERROR loading {path.name}: {e}")
        return None
    if len(y) < int(sr * min_duration) or np.sqrt(np.mean(y ** 2)) < 1e-4:
        return None
    n = int(sr * dur)
    if len(y) >= n:
        hop = int(sr * 0.25)
        energies = [(np.mean(y[s:s + n] ** 2), s) for s in range(0, len(y) - n + 1, hop)]
        start = max(energies)[1] if energies else 0
        return y[start:start + n]
    return np.pad(y, (0, n - len(y)))


def preprocess_folder(folder: Path, *, sr: int, dur: float, min_duration: float, keep_mp3: bool) -> int:
    mp3s = sorted(folder.glob("*.mp3"))
    wavs = sorted(folder.glob("*.wav"))
    if not mp3s:
        return len(wavs)
    converted = 0
    for mp3 in mp3s:
        wav = mp3.with_suffix(".wav")
        if wav.exists():
            converted += 1
            continue
        audio = process_file(mp3, sr=sr, dur=dur, min_duration=min_duration)
        if audio is None:
            continue
        sf.write(str(wav), audio, sr)
        converted += 1
        if not keep_mp3:
            mp3.unlink()
    return converted


def preprocess_all(clips_dir: Path, species_rows: List[dict], *, sr: int, dur: float, min_duration: float,
                   keep_mp3: bool, min_clips_warn: int = 30) -> Dict[str, int]:
    print(f"Processing {clips_dir} -> {sr} Hz, {dur} s, mono")
    stats: Dict[str, int] = {}
    for r in species_rows:
        folder = clips_dir / r["folder"]
        if not folder.is_dir():
            print(f"  [{r['label']}] {folder.name}: directory not found")
            stats[r["folder"]] = 0
            continue
        stats[r["folder"]] = preprocess_folder(folder, sr=sr, dur=dur, min_duration=min_duration, keep_mp3=keep_mp3)
        print(f"  [{r['label']}] {folder.name}: {stats[r['folder']]} clips")
    low = [k for k, v in stats.items() if v < min_clips_warn]
    print(f"\n  total: {sum(stats.values())} clips across {len(stats)} species")
    if low:
        print(f"  WARNING: fewer than {min_clips_warn} clips for {low}")
    return stats
