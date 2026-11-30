"""Build a multilingual real-deepfake + scam-call dataset manifest.

Combines:
  * ASVspoof 2019 LA      - English bonafide/spoof (already prepared)
  * IndicSynth            - Hindi/Gujarati spoofed speech (HF, open)
  * FLEURS hi_in/gu_in    - Hindi/Gujarati real speech (HF, open)
  * scam-nonscam calls    - real-world English scam/non-scam phone audio (HF, open)

Output: data/multilingual/manifest.csv with columns
    path,label,split,language,source,speaker_id,system_id,scam_label

Usage:
    python -m deepfake.multilingual_dataset \
        --out data/multilingual --per-lang 600 --scam-per-class 200
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import tarfile
import time
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

from deepfake.real_dataset import PAGE, SR, SEG_SAMPLES, get_page, to_wav_bytes

HF = "https://huggingface.co/datasets"
ROWS = "https://datasets-server.huggingface.co/rows"
FIELDS = ["path", "label", "split", "language", "source",
          "speaker_id", "system_id", "scam_label"]


def segment_bytes(data: bytes) -> bytes:
    """Decode audio bytes -> one peak-normalized 4 s mono WAV."""
    audio, sr = sf.read(io.BytesIO(data), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        import scipy.signal as sig
        audio = sig.resample_poly(audio, SR, sr).astype(np.float32)
    if len(audio) >= SEG_SAMPLES:
        s = np.random.randint(0, len(audio) - SEG_SAMPLES + 1)
        seg = audio[s:s + SEG_SAMPLES]
    else:
        seg = np.tile(audio, int(np.ceil(SEG_SAMPLES / max(len(audio), 1))))[:SEG_SAMPLES]
    peak = np.abs(seg).max()
    if peak > 1e-8:
        seg = seg / peak * 0.9
    buf = io.BytesIO()
    sf.write(buf, seg, SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def download_file(url: str, dest: Path):
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.replace(dest)


def split_rows(rows: list[dict]) -> list[dict]:
    """Deterministic 70/15/15 split; rows are ordered by speaker in these sets."""
    n = len(rows)
    for i, r in enumerate(rows):
        r["split"] = "train" if i < int(0.7*n) else (
            "validation" if i < int(0.85*n) else "test")
    return rows


def add_indic_synth(lang: str, code: str, n: int, out_dir: Path,
                    parquet_dir: Path) -> list[dict]:
    print(f"\n=== IndicSynth {lang} (spoof) ===")
    # Prefer a locally cached parquet shard (the rows API is often unavailable
    # for this very large dataset). Each shard holds ~1900 utterances.
    shard = parquet_dir / f"{lang.lower()}.parquet"
    if shard.exists():
        import pyarrow.parquet as pq
        collected = []
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=32):
            for row in batch.to_pylist():
                audio = row.get("audio") or {}
                row["audio_file_name"] = f"indicsynth_{code}_{len(collected)}"
                row["speaker_id"] = str(row.get("Source Speaker_ID", "unknown"))
                row["system_id"] = row.get("Generative Model", "unknown")
                collected.append(row)
                if len(collected) >= n:
                    break
            if len(collected) >= n:
                break
        print(f"  loaded {len(collected)} rows from {shard}")
        outdir = out_dir / f"indicsynth_{code}"
        outdir.mkdir(parents=True, exist_ok=True)
        manifest = []
        for i, row in enumerate(collected):
            wav = segment_bytes(row["audio"]["bytes"])
            name = f"{row['audio_file_name']}.wav"
            (outdir / name).write_bytes(wav)
            manifest.append({
                "path": str(Path(f"indicsynth_{code}") / name), "label": 1,
                "language": code, "source": "IndicSynth",
                "speaker_id": row["speaker_id"], "system_id": row["system_id"],
                "scam_label": "",
            })
        return split_rows(manifest)

    collected = []
    offset = 0
    while len(collected) < n:
        r = requests.get(ROWS, params={
            "dataset": "vdivyasharma/IndicSynth", "config": lang,
            "split": "train", "offset": offset, "length": PAGE,
        }, timeout=60)
        if r.status_code == 429:
            print("  rate limited; waiting 30s")
            time.sleep(30)
            continue
        r.raise_for_status()
        page = r.json()["rows"]
        if not page:
            break
        for item in page:
            row = item["row"]
            row["audio_file_name"] = f"indicsynth_{lang}_{offset}_{len(collected)}"
            row["speaker_id"] = str(row.get("Source Speaker_ID", "unknown"))
            row["system_id"] = row.get("Generative Model", "unknown")
            collected.append(row)
            if len(collected) >= n:
                break
        offset += len(page)
        print(f"  scanned {offset} -> {len(collected)}")
        time.sleep(1.0)

    outdir = out_dir / f"indicsynth_{code}"
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, row in enumerate(collected):
        wav = to_wav_bytes(row)
        name = f"{row['audio_file_name']}.wav"
        (outdir / name).write_bytes(wav)
        manifest.append({"path": str((Path(f"indicsynth_{code}") / name)),
                         "label": 1, "language": code, "source": "IndicSynth",
                         "speaker_id": row["speaker_id"],
                         "system_id": row["system_id"], "scam_label": ""})
    return split_rows(manifest)


def add_fleurs(code: str, n: int, out_dir: Path) -> list[dict]:
    print(f"\n=== FLEURS {code} (real) ===")
    hf_code = {"hi": "hi_in", "gu": "gu_in"}.get(code, code)
    url = f"{HF}/google/fleurs/resolve/main/data/{hf_code}/audio/dev.tar.gz"
    archive = out_dir / f"fleurs_{code}_dev.tar.gz"
    download_file(url, archive)
    outdir = out_dir / f"fleurs_{code}"
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = []
    with tarfile.open(archive, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and
                   m.name.lower().endswith((".wav", ".flac", ".mp3"))]
        print(f"  {len(members)} audio files in archive")
        for i, m in enumerate(members[:n]):
            data = tf.extractfile(m).read()
            wav = segment_bytes(data)
            name = f"{code}_{i}.wav"
            (outdir / name).write_bytes(wav)
            manifest.append({"path": str(Path(f"fleurs_{code}") / name),
                             "label": 0, "language": code, "source": "FLEURS",
                             "speaker_id": code, "system_id": "-", "scam_label": ""})
    return split_rows(manifest)


def add_scam_calls(n: int, out_dir: Path) -> list[dict]:
    """Real-world scam/non-scam phone audio; all are real voices (label 0)."""
    print("\n=== scam-nonscam-youtube-calls (real phone audio) ===")
    manifest = []
    repo = "sumitkant/scam-nonscam-youtube-calls/resolve/main"
    for scam, fname in [(1, "SCAM.tar.gz"), (0, "NONSCAM.tar.gz")]:
        archive = out_dir / fname
        download_file(f"{HF}/{repo}/{fname}", archive)
        outdir = out_dir / ("scam" if scam else "nonscam")
        outdir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile() and
                       m.name.lower().endswith((".wav", ".flac", ".mp3", ".m4a"))]
            print(f"  {fname}: {len(members)} audio files")
            for i, m in enumerate(members[:n]):
                try:
                    wav = segment_bytes(tf.extractfile(m).read())
                except Exception:
                    continue
                name = f"{'scam' if scam else 'nonscam'}_{i}.wav"
                (outdir / name).write_bytes(wav)
                manifest.append({
                    "path": str(Path(outdir.name) / name), "label": 0,
                    "language": "en", "source": "scam_calls",
                    "speaker_id": "unknown", "system_id": "-",
                    "scam_label": scam,
                })
    return split_rows(manifest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/multilingual")
    ap.add_argument("--asvspoof-manifest", default="data/asvspoof2019/manifest.csv")
    ap.add_argument("--per-lang", type=int, default=600)
    ap.add_argument("--scam-per-class", type=int, default=200)
    ap.add_argument("--skip-scam", action="store_true")
    ap.add_argument("--indic-parquet-dir", default=None,
                    help="Optional directory containing hindi.parquet / "
                         "gujarati.parquet shards. Defaults to "
                         "data/cache/indic_parquet (falls back to the HF rows API).")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir = (Path(args.indic_parquet_dir) if args.indic_parquet_dir
                   else Path("data/cache/indic_parquet"))
    all_rows = []

    base = Path(args.asvspoof_manifest)
    if base.exists():
        with base.open() as f:
            for r in csv.DictReader(f):
                r.setdefault("language", "en")
                r.setdefault("source", "ASVspoof2019")
                r.setdefault("speaker_id", "")
                r.setdefault("system_id", "")
                r.setdefault("scam_label", "")
                # ASVspoof files live under data/asvspoof2019/, not under the
                # combined output directory.
                if not r["path"].replace("\\", "/").startswith("../asvspoof2019/"):
                    r["path"] = (Path("../asvspoof2019") / r["path"].replace("\\", "/")).as_posix()
                all_rows.append({k: r.get(k, "") for k in FIELDS})

    for lang, code in [("Hindi", "hi"), ("Gujarati", "gu")]:
        all_rows += add_indic_synth(lang, code, args.per_lang, out_dir,
                                    parquet_dir)
        all_rows += add_fleurs(code, args.per_lang, out_dir)

    if not args.skip_scam and args.scam_per_class > 0:
        all_rows += add_scam_calls(args.scam_per_class, out_dir)

    mpath = out_dir / "manifest.csv"
    with mpath.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nWrote {len(all_rows)} clips -> {mpath}")


if __name__ == "__main__":
    main()
