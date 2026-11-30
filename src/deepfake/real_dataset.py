"""Download a balanced, attack-stratified subset of ASVspoof 2019 LA.

Source: https://huggingface.co/datasets/Bisher/ASVspoof_2019_LA

Improvements over sequential offset=0 fetching:
  * Queries the split row count and strides evenly across the entire split so
    ALL training/validation spoof systems (A01..A06, including Voice Conversion
    attacks A05/A06) and all eval attacks (A07..A19) are represented evenly.
  * Trims leading/trailing dead silence before extracting the 4 s segment and
    always writes POSIX paths in manifest.csv.

Usage:
    python -m deepfake.real_dataset --out data/asvspoof2019
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

API = "https://datasets-server.huggingface.co/rows"
SIZE_API = "https://datasets-server.huggingface.co/size"
DATASET = "Bisher/ASVspoof_2019_LA"
CONFIG = "default"
PAGE = 100
SR = 16000
SEG_SAMPLES = 4 * SR

SPLIT_SYSTEMS = {
    "train": ["A01", "A02", "A03", "A04", "A05", "A06"],
    "validation": ["A01", "A02", "A03", "A04", "A05", "A06"],
    "test": [f"A{i:02d}" for i in range(7, 20)],
}


def get_split_num_rows(split: str) -> int:
    try:
        r = requests.get(SIZE_API, params={"dataset": DATASET}, timeout=30)
        if r.ok:
            for s in r.json().get("size", {}).get("splits", []):
                if s.get("split") == split and s.get("num_rows"):
                    return int(s["num_rows"])
    except Exception:
        pass
    return {"train": 25380, "validation": 24844, "test": 71237}.get(split, 25000)


def _page_urls_expired(rows: list[dict]) -> bool:
    """Check whether cached HF signed audio URLs have expired."""
    import re

    now = time.time()
    for row in rows[:3]:
        audio = row.get("audio") or []
        if not audio:
            continue
        src = audio[0].get("src", "")
        m = re.search(r"Expires=(\d+)", src)
        if m and int(m.group(1)) < now + 120:
            return True
    return False


def get_page(split: str, offset: int, cache_dir: Path | None = None,
             retries: int = 6) -> list[dict]:
    cache = None
    if cache_dir is not None:
        cache = cache_dir / f"{split}_{offset}.json"
        if cache.exists():
            cached = json.loads(cache.read_text())
            if cached and not _page_urls_expired(cached):
                return cached
    for attempt in range(retries):
        try:
            r = requests.get(
                API,
                params={
                    "dataset": DATASET,
                    "config": CONFIG,
                    "split": split,
                    "offset": offset,
                    "length": PAGE,
                },
                timeout=60,
            )
            if r.status_code == 429:
                wait = min(60, 4 * (2 ** attempt))
                print(f"  rate-limited, waiting {wait}s ...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            rows = [row["row"] for row in r.json()["rows"]]
            if cache is not None:
                cache.write_text(json.dumps(rows))
            time.sleep(1.0)
            return rows
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3 + 4 * attempt)
    return []


def trim_silence(audio: np.ndarray, top_db: float = 35.0) -> np.ndarray:
    """Trim leading/trailing silence below ``-top_db`` relative to peak."""
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-6:
        return audio
    thr = peak * (10.0 ** (-top_db / 20.0))
    idx = np.where(np.abs(audio) > thr)[0]
    if idx.size == 0:
        return audio
    start = max(0, int(idx[0]) - int(0.05 * SR))
    end = min(len(audio), int(idx[-1]) + int(0.05 * SR))
    trimmed = audio[start:end]
    return trimmed if trimmed.size >= int(0.4 * SR) else audio


def to_wav_bytes(meta: dict) -> bytes:
    src = meta["audio"][0]["src"]
    for attempt in range(4):
        try:
            r = requests.get(src, timeout=60)
            r.raise_for_status()
            audio, sr = sf.read(io.BytesIO(r.content), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != SR:
                import scipy.signal as sig

                audio = sig.resample_poly(audio, SR, sr).astype(np.float32)
            audio = trim_silence(audio)
            if len(audio) >= SEG_SAMPLES:
                start = np.random.randint(0, len(audio) - SEG_SAMPLES + 1)
                seg = audio[start : start + SEG_SAMPLES]
            else:
                reps = int(np.ceil(SEG_SAMPLES / max(len(audio), 1)))
                seg = np.tile(audio, reps)[:SEG_SAMPLES]
            peak = np.abs(seg).max()
            if peak > 1e-8:
                seg = seg / peak * 0.9
            buf = io.BytesIO()
            sf.write(buf, seg, SR, format="WAV", subtype="PCM_16")
            return buf.getvalue()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)
    return b""


def prepare_split(split: str, need: dict[int, int], out_dir: Path, seed: int) -> list[dict]:
    """Sample balanced bonafide and attack-stratified spoof rows across the full split."""
    rng = np.random.RandomState(seed)
    np.random.seed(seed)
    page_cache = out_dir / ".pages"
    page_cache.mkdir(parents=True, exist_ok=True)

    total_rows = get_split_num_rows(split)
    expected_systems = SPLIT_SYSTEMS.get(split, [])
    per_sys_target = max(1, (need[1] + len(expected_systems) - 1) // max(len(expected_systems), 1))

    bonafide_rows: list[dict] = []
    spoof_by_sys: dict[str, list[dict]] = defaultdict(list)
    seen_files: set[str] = set()

    # Probe bonafide-rich region (first 2600 rows in train/val) plus evenly
    # spaced pages across the entire split so all systems A01..A06 / A07..A19 appear.
    if split in ("train", "validation"):
        bonafide_offsets = list(range(0, min(2600, total_rows), 200))
        spoof_offsets = [
            int(round(o / 100.0) * 100)
            for o in np.linspace(2600, max(2600, total_rows - PAGE), 24)
        ]
        offsets = list(dict.fromkeys(bonafide_offsets + spoof_offsets))
    else:
        offsets = list(dict.fromkeys([
            int(round(o / 100.0) * 100)
            for o in np.linspace(0, max(0, total_rows - PAGE), 32)
        ]))
    probe_queue = list(offsets)
    visited = set(offsets)

    while probe_queue:
        have_bonafide = len(bonafide_rows) >= need.get(0, 0)
        have_all_sys = all(len(spoof_by_sys[s]) >= per_sys_target for s in expected_systems)
        if have_bonafide and have_all_sys:
            break
        off = probe_queue.pop(0)
        if off < 0 or off >= total_rows:
            continue
        page = get_page(split, off, page_cache)
        for row in page:
            fname = row.get("audio_file_name", "")
            if fname in seen_files:
                continue
            seen_files.add(fname)
            label = int(row["key"])
            if label == 0:
                if len(bonafide_rows) < need.get(0, 0):
                    bonafide_rows.append(row)
            else:
                sys_id = row.get("system_id") or "-"
                if len(spoof_by_sys[sys_id]) < per_sys_target:
                    spoof_by_sys[sys_id].append(row)

        # If a known system isn't full yet, check adjacent +100 / +200 pages around hits
        if not probe_queue:
            missing_sys = [s for s in expected_systems if len(spoof_by_sys[s]) < per_sys_target]
            if missing_sys or not have_bonafide:
                for cand in list(visited):
                    for delta in (100, 200, -100):
                        nxt = cand + delta
                        if 0 <= nxt < total_rows and nxt not in visited:
                            visited.add(nxt)
                            probe_queue.append(nxt)
                probe_queue = probe_queue[:30]

    spoof_rows: list[dict] = []
    for sys_id in sorted(spoof_by_sys):
        spoof_rows.extend(spoof_by_sys[sys_id])
    rng.shuffle(spoof_rows)
    spoof_rows = spoof_rows[: need.get(1, 0)]
    bonafide_rows = bonafide_rows[: need.get(0, 0)]

    print(
        f"  {split}: collected bonafide={len(bonafide_rows)}, "
        f"spoof={len(spoof_rows)} across systems={ {k: len(v) for k, v in sorted(spoof_by_sys.items())} }"
    )

    outdir = out_dir / split
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [(split, 0, r) for r in bonafide_rows] + [(split, 1, r) for r in spoof_rows]

    manifest = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(to_wav_bytes, row): (split, label, row) for split, label, row in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            _, label, row = futures[fut]
            wav = fut.result()
            name = f"{row['audio_file_name']}_{i}.wav"
            path = outdir / name
            path.write_bytes(wav)
            manifest.append({
                "path": path.relative_to(out_dir).as_posix(),
                "label": label,
                "split": split,
                "speaker_id": row["speaker_id"],
                "system_id": row["system_id"] or "-",
            })
            if i % 200 == 0:
                print(f"    wrote {i}/{len(jobs)} wavs")
    rng.shuffle(manifest)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/asvspoof2019")
    ap.add_argument("--train-per-class", type=int, default=1200)
    ap.add_argument("--dev-per-class", type=int, default=300)
    ap.add_argument("--test-per-class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_manifest = []
    for split, n in [
        ("train", args.train_per_class),
        ("validation", args.dev_per_class),
        ("test", args.test_per_class),
    ]:
        print(f"\n=== {split}: {n} per class ===")
        all_manifest += prepare_split(split, {0: n, 1: n}, out_dir, args.seed)

    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "split", "speaker_id", "system_id"])
        w.writeheader()
        w.writerows(all_manifest)
    print(f"\nDone: {len(all_manifest)} clips -> {manifest_path}")


if __name__ == "__main__":
    main()
