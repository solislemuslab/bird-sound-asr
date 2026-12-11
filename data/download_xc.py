"""Download Xeno-Canto recordings: either the frozen list of recording IDs used in the paper, or a fresh
query of the Xeno-Canto API v3 (https://xeno-canto.org/explore/api; needs XC_API_KEY)."""
from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

XC_API = "https://xeno-canto.org/api/3/recordings"
USER_AGENT = "bird-sound-asr/1.0 (academic research)"
QUALITY_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "no score": 5}


def query_xc(species_name: str, api_key: str, page: int = 1) -> dict:
    parts = species_name.strip().split()
    if len(parts) >= 2:
        query = f'gen:{parts[0]}+sp:{parts[1]}+q:">D"+grp:birds'
    else:
        query = f'sp:"{species_name}"+grp:birds'
    url = f"{XC_API}?query={query}&page={page}&per_page=500&key={api_key}"
    with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=30) as resp:
        import json

        return json.loads(resp.read().decode())


def download_file(url: str, dest: Path) -> bool:
    if dest.exists():
        return True
    if url.startswith("//"):
        url = "https:" + url
    try:
        with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=60) as resp:
            dest.write_bytes(resp.read())
        return True
    except (HTTPError, URLError, TimeoutError) as e:
        print(f"    FAILED {url}: {e}")
        return False


def _parse_length(s: str) -> float:
    try:
        parts = str(s).split(":")
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        return float(s)
    except (ValueError, IndexError):
        return 0.0


def _existing_ids(folder: Path) -> set:
    return {p.stem for p in folder.glob("XC*") if p.suffix.lower() in (".mp3", ".wav")}


def download_species(sci_name: str, out_dir: Path, *, max_recordings: int, api_key: str, min_quality: str = "B",
                     min_duration: float = 3.0, exclude_types: Sequence[str] = ("alarm", "drumming", "mechanical"),
                     dry_run: bool = False) -> int:
    """Best-quality-first download of up to max_recordings songs/calls of one species."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = _existing_ids(out_dir)
    if len(existing) >= max_recordings:
        print(f"  {sci_name}: already have {len(existing)} files, skipping")
        return len(existing)

    recordings, page = [], 1
    while True:
        try:
            data = query_xc(sci_name, api_key, page=page)
        except Exception as e:
            print(f"  API error: {e}")
            break
        recs = data.get("recordings", [])
        if not recs:
            break
        recordings.extend(recs)
        if page >= int(data.get("numPages", 1)):
            break
        page += 1
        time.sleep(1)

    recordings.sort(key=lambda r: (QUALITY_ORDER.get(r.get("q", "no score"), 5), -_parse_length(r.get("length", "0:00"))))
    max_q = QUALITY_ORDER.get(str(min_quality).upper(), 5) if min_quality else 5
    filtered = [r for r in recordings
                if _parse_length(r.get("length", "0:00")) >= float(min_duration)
                and QUALITY_ORDER.get(r.get("q", "no score"), 5) <= max_q
                and not any(t in str(r.get("type", "")).lower() for t in exclude_types)]
    print(f"  {sci_name}: {len(recordings)} recordings, {len(filtered)} after filtering")

    downloaded = 0
    for rec in filtered:
        if len(existing) + downloaded >= max_recordings:
            break
        xc_id = str(rec.get("id", "unknown"))
        if f"XC{xc_id}" in existing:
            continue
        dest = out_dir / f"XC{xc_id}.mp3"
        if dry_run:
            print(f"    [dry run] XC{xc_id} ({rec.get('q', '?')}, {rec.get('length', '?')})")
            downloaded += 1
            continue
        print(f"    XC{xc_id} ({rec.get('q', '?')} quality, {rec.get('length', '?')})")
        if download_file(str(rec.get("file", "")), dest):
            downloaded += 1
        time.sleep(0.5)
    total = len(existing) + downloaded
    print(f"  {sci_name}: {total} files")
    return total


def download_frozen(csv_path: str, clips_dir: Path, *, only_folders: Optional[Sequence[str]] = None,
                    dry_run: bool = False) -> Dict[str, int]:
    """Fetch exactly the recordings listed in a (folder, xc_id) CSV via https://xeno-canto.org/<id>/download."""
    by_folder: Dict[str, List[str]] = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            by_folder.setdefault(row["folder"], []).append(str(row["xc_id"]))
    totals: Dict[str, int] = {}
    for folder, ids in by_folder.items():
        if only_folders and folder not in only_folders:
            continue
        out_dir = clips_dir / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        existing = _existing_ids(out_dir)
        todo = [i for i in ids if f"XC{i}" not in existing]
        print(f"  {folder}: {len(ids)} recordings ({len(todo)} to fetch)")
        got = len(ids) - len(todo)
        for xc_id in todo:
            if dry_run:
                got += 1
                continue
            if download_file(f"https://xeno-canto.org/{xc_id}/download", out_dir / f"XC{xc_id}.mp3"):
                got += 1
            time.sleep(0.5)
        totals[folder] = got
    return totals
