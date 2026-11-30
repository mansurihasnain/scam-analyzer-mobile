"""Download a balanced subset of the real ASVspoof 2019 LA dataset.

Source: https://huggingface.co/datasets/Bisher/ASVspoof_2019_LA
(ASVspoof 2019 LA, (c) CSTR University of Edinburgh, Open Data Commons licence.)

Only a subset is fetched using the Hugging Face datasets-server rows API, so the
full ~7.5 GB parquet files are never downloaded. Each utterance is converted to
one 16 kHz mono 4-second WAV (peak-normalized to 0.9), matching the model input.

Usage:
    python -m deepfake.real_dataset --out data/asvspoof2019
"""
from __future__ import annotations

import argparse
import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

API = "https://datasets-server.huggingface.co/rows"
DATASET = "Bisher/ASVspoof_2019_LA"
CONFIG = "default"
PAGE = 100
SR = 16000
SEG_SAMPLES = 4 * SR


def get_page(split: str, offset: int, cache_dir: Path | None = None,
             retries: int = 6) -> list[dict]:
    cache = None
    if cache_dir is not None:
        cache = cache_dir / f"{split}_{offset}.json"
        if cache.exists():
            import json
            return json.loads(cache.read_text())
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
                wait = min(90, 5 * (2 ** attempt))
                print(f"  rate-limited, waiting {wait}s ...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            rows = [row["row"] for row in r.json()["rows"]]
            if cache is not None:
                import json
                cache.write_text(json.dumps(rows))
            time.sleep(1.0)  # be gentle with the public API
            return rows
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3 + 5 * attempt)
    return []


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
                # should not happen for ASVspoof 2019 LA
                import scipy.signal as sig
                audio = sig.resample_poly(audio, SR, sr).astype(np.float32)
            # one 4 s window per utterance; short clips are tiled
            if len(audio) >= SEG_SAMPLES:
                start = np.random.randint(0, len(audio) - SEG_SAMPLES + 1)
                seg = audio[start:start + SEG_SAMPLES]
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
    """Scan pages until `need[label]` examples of each class are collected."""
    rng = np.random.RandomState(seed)
    np.random.seed(seed)
    collected: dict[int, list[dict]] = {0: [], 1: []}
    offset = 0
    page_cache = out_dir / ".pages"
    page_cache.mkdir(parents=True, exist_ok=True)
    while any(len(collected[k]) < need.get(k, 0) for k in (0, 1)):
        page = get_page(split, offset, page_cache)
        if not page:
            raise RuntimeError(f"dataset rows API returned no data at offset {offset}")
        for row in page:
            label = int(row["key"])
            if len(collected[label]) < need.get(label, 0):
                collected[label].append(row)
        offset += len(page)
        print(f"  {split}: scanned {offset} rows -> "
              f"bonafide {len(collected[0])}/{need.get(0,0)}, "
              f"spoof {len(collected[1])}/{need.get(1,0)}")
        if offset > 80000:
            raise RuntimeError("scanned too many rows; check dataset labels")

    outdir = out_dir / split
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for label, rows in collected.items():
        for row in rows:
            jobs.append((split, label, row))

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
    ap.add_argument("--train-per-class", type=int, default=1000)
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
