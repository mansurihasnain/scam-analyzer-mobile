"""Build a balanced, speaker-disjoint multilingual real-deepfake + scam-call dataset.

Resolves source-confounding and speaker overlap by:
  1. Using attack-stratified ASVspoof 2019 LA (A01..A06 train/val, A07..A19 test).
  2. Sampling Hindi & Gujarati spoofs from BOTH IndicSynth generators (freevc24 VC
     and xtts_v2 zero-shot TTS) across dataset offsets.
  3. Pairing Hindi & Gujarati real speech from BOTH FLEURS (with true speaker IDs
     parsed from dev.tsv / test.tsv) AND SPRINGLab IndicTTS (the studio source
     domain behind IndicSynth) so real and spoof share acoustic domain.
  4. Enforcing strict speaker-disjoint train/validation/test splits via
     GroupShuffleSplit-style grouping and asserting zero speaker overlap.

Output: data/multilingual/manifest.csv with columns
    path,label,split,language,source,speaker_id,system_id,scam_label
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

from deepfake.real_dataset import PAGE, SR, SEG_SAMPLES, trim_silence

HF = "https://huggingface.co/datasets"
ROWS = "https://datasets-server.huggingface.co/rows"
SIZE_API = "https://datasets-server.huggingface.co/size"
FIELDS = [
    "path",
    "label",
    "split",
    "language",
    "source",
    "speaker_id",
    "system_id",
    "scam_label",
]


def segment_bytes(data: bytes) -> bytes:
    """Decode audio bytes -> silence-trimmed, peak-normalized 4 s mono WAV."""
    audio, sr = sf.read(io.BytesIO(data), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        import scipy.signal as sig

        audio = sig.resample_poly(audio, SR, sr).astype(np.float32)
    audio = trim_silence(audio)
    if len(audio) >= SEG_SAMPLES:
        s = np.random.randint(0, len(audio) - SEG_SAMPLES + 1)
        seg = audio[s : s + SEG_SAMPLES]
    else:
        seg = np.tile(audio, int(np.ceil(SEG_SAMPLES / max(len(audio), 1))))[:SEG_SAMPLES]
    peak = np.abs(seg).max()
    if peak > 1e-8:
        seg = seg / peak * 0.9
    buf = io.BytesIO()
    sf.write(buf, seg, SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def download_file(url: str, dest: Path) -> None:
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


def _fetch_audio_bytes(meta: dict) -> bytes:
    src = meta["audio"][0]["src"]
    for attempt in range(4):
        try:
            r = requests.get(src, timeout=60)
            r.raise_for_status()
            return segment_bytes(r.content)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)
    return b""


def split_rows_by_speaker(rows: list[dict], seed: int = 42) -> list[dict]:
    """
    Assign splits deterministically by (source, speaker_id) so no speaker ever
    leaks across train / validation / test — even across languages.
    """
    by_group: dict[str, list[dict]] = defaultdict(list)
    for idx, r in enumerate(rows):
        sp = str(r.get("speaker_id") or "").strip()
        if not sp or sp == "unknown":
            group = f"anon_{r.get('source', '')}_{idx}"
        else:
            group = f"{r.get('source', '')}::{sp}"
        by_group[group].append(r)

    groups = sorted(by_group.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)

    # Track per-(language, label, system_id) split counts so every language, class,
    # and generator stays balanced across train / validation / test.
    strata_counts: dict[tuple[str, int, str, str], int] = defaultdict(int)
    strata_totals: dict[tuple[str, int, str], int] = defaultdict(int)
    for r in rows:
        strata_totals[(r.get("language", ""), int(r["label"]), r.get("system_id", "-"))] += 1

    split_ratios = {"train": 0.70, "validation": 0.15, "test": 0.15}

    for g in groups:
        g_rows = by_group[g]
        g_strata = {(r.get("language", ""), int(r["label"]), r.get("system_id", "-")) for r in g_rows}

        def _deficit(sp_name: str) -> float:
            ratio = split_ratios[sp_name]
            score = 0.0
            for st in g_strata:
                target = max(ratio * strata_totals[st], 1.0)
                score += (target - strata_counts[(st[0], st[1], st[2], sp_name)]) / target
            return score / max(len(g_strata), 1)

        best_split = max(("train", "validation", "test"), key=_deficit)
        for r in g_rows:
            r["split"] = best_split
            strata_counts[(r.get("language", ""), int(r["label"]), r.get("system_id", "-"), best_split)] += 1

    return rows


def _get_hf_num_rows(dataset: str, config: str, split: str = "train") -> int:
    try:
        r = requests.get(SIZE_API, params={"dataset": dataset}, timeout=20)
        if r.ok:
            for s in r.json().get("size", {}).get("splits", []):
                if s.get("config") == config and s.get("split") == split and s.get("num_rows"):
                    return int(s["num_rows"])
    except Exception:
        pass
    return 100000


def add_indic_synth(
    lang: str, code: str, n: int, out_dir: Path, parquet_dir: Path
) -> list[dict]:
    print(f"\n=== IndicSynth {lang} (spoof: freevc24 + xtts_v2) ===")
    outdir = out_dir / f"indicsynth_{code}"
    outdir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    shard = parquet_dir / f"{lang.lower()}.parquet"
    if shard.exists():
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(shard)
        collected = []
        for batch in pf.iter_batches(batch_size=32):
            for row in batch.to_pylist():
                collected.append(row)
                if len(collected) >= n:
                    break
            if len(collected) >= n:
                break
        for i, row in enumerate(collected):
            wav = segment_bytes(row["audio"]["bytes"])
            name = f"indicsynth_{code}_{i}.wav"
            (outdir / name).write_bytes(wav)
            manifest.append({
                "path": (Path(f"indicsynth_{code}") / name).as_posix(),
                "label": 1,
                "language": code,
                "source": "IndicSynth",
                "speaker_id": str(row.get("Source Speaker_ID", "unknown")),
                "system_id": row.get("Generative Model", "unknown"),
                "scam_label": "",
            })
        return split_rows_by_speaker(manifest)

    total_rows = _get_hf_num_rows("vdivyasharma/IndicSynth", lang, "train")
    # Sample across both early (freevc24) and late (xtts_v2) segments of IndicSynth
    probe_offsets = sorted({
        int(round(o / 100.0) * 100)
        for o in np.linspace(0, max(0, total_rows - PAGE), 18)
    })

    by_model: dict[str, list[dict]] = defaultdict(list)
    per_model_cap = max(1, (n + 1) // 2)

    for off in probe_offsets:
        if sum(len(v) for v in by_model.values()) >= n:
            break
        for attempt in range(4):
            r = requests.get(
                ROWS,
                params={
                    "dataset": "vdivyasharma/IndicSynth",
                    "config": lang,
                    "split": "train",
                    "offset": off,
                    "length": min(50, PAGE),
                },
                timeout=60,
            )
            if r.status_code == 429:
                time.sleep(20)
                continue
            if r.status_code == 422:
                break
            r.raise_for_status()
            for item in r.json().get("rows", []):
                row = item["row"]
                gen = row.get("Generative Model", "unknown")
                if len(by_model[gen]) < per_model_cap:
                    by_model[gen].append(row)
            break
        time.sleep(0.4)

    collected = []
    for gen in sorted(by_model):
        collected.extend(by_model[gen])
    collected = collected[:n]
    print(f"  collected {len(collected)} rows across models: { {k: len(v) for k, v in sorted(by_model.items())} }")

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {}
        for i, row in enumerate(collected):
            name = f"indicsynth_{code}_{i}.wav"
            dest = outdir / name
            sp_val = row.get("Source Speaker_ID")
            if sp_val is None or str(sp_val).strip() in ("", "None", "unknown"):
                sp_val = row.get("Target Speaker ID")
            sp_str = (
                f"{code}_{sp_val}"
                if sp_val is not None and str(sp_val).strip() not in ("", "None", "unknown")
                else f"indicsynth_{code}_{i // 20}"
            )
            if dest.exists() and dest.stat().st_size > 1024:
                manifest.append({
                    "path": (Path(f"indicsynth_{code}") / name).as_posix(),
                    "label": 1,
                    "language": code,
                    "source": "IndicSynth",
                    "speaker_id": sp_str,
                    "system_id": row.get("Generative Model", "unknown"),
                    "scam_label": "",
                })
                continue
            futures[pool.submit(_fetch_audio_bytes, row)] = (i, row, name, dest, sp_str)
        for idx_done, fut in enumerate(as_completed(futures), 1):
            i, row, name, dest, sp_str = futures[fut]
            wav = fut.result()
            dest.write_bytes(wav)
            if idx_done % 100 == 0:
                print(f"    wrote {idx_done}/{len(futures)} new indicsynth_{code} wavs")
            manifest.append({
                "path": (Path(f"indicsynth_{code}") / name).as_posix(),
                "label": 1,
                "language": code,
                "source": "IndicSynth",
                "speaker_id": sp_str,
                "system_id": row.get("Generative Model", "unknown"),
                "scam_label": "",
            })
    return split_rows_by_speaker(manifest)


def add_indic_tts_real(code: str, n: int, out_dir: Path) -> list[dict]:
    """Real studio human speech from SPRINGLab IndicTTS (same speaker domain as IndicSynth)."""
    ds_name = "SPRINGLab/IndicTTS-Hindi" if code == "hi" else "SPRINGLab/IndicTTS_Gujarati"
    print(f"\n=== {ds_name} (real studio speech) ===")
    total_rows = _get_hf_num_rows(ds_name, "default", "train")
    offsets = sorted({
        int(round(o / 100.0) * 100)
        for o in np.linspace(0, max(0, total_rows - PAGE), 16)
    })

    outdir = out_dir / f"indictts_{code}"
    outdir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    collected: list[dict] = []

    for off in offsets:
        if len(collected) >= n:
            break
        for attempt in range(3):
            r = requests.get(
                ROWS,
                params={"dataset": ds_name, "config": "default", "split": "train", "offset": off, "length": 40},
                timeout=60,
            )
            if r.status_code == 429:
                time.sleep(20)
                continue
            if r.status_code == 422:
                print(f"  skipping offset={off} (HF 422)")
                break
            r.raise_for_status()
            for item in r.json().get("rows", []):
                collected.append(item["row"])
                if len(collected) >= n:
                    break
            break
        time.sleep(0.4)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {}
        for i, row in enumerate(collected[:n]):
            name = f"indictts_{code}_{i}.wav"
            dest = outdir / name
            sp_bucket = f"{code}_g{row.get('gender', 0)}_b{i // 20}"
            if dest.exists() and dest.stat().st_size > 1024:
                manifest.append({
                    "path": (Path(f"indictts_{code}") / name).as_posix(),
                    "label": 0,
                    "language": code,
                    "source": "IndicTTS",
                    "speaker_id": sp_bucket,
                    "system_id": "-",
                    "scam_label": "",
                })
                continue
            futures[pool.submit(_fetch_audio_bytes, row)] = (i, row, name, dest, sp_bucket)
        for idx_done, fut in enumerate(as_completed(futures), 1):
            i, row, name, dest, sp_bucket = futures[fut]
            wav = fut.result()
            dest.write_bytes(wav)
            if idx_done % 100 == 0:
                print(f"    wrote {idx_done}/{len(futures)} new indictts_{code} wavs")
            manifest.append({
                "path": (Path(f"indictts_{code}") / name).as_posix(),
                "label": 0,
                "language": code,
                "source": "IndicTTS",
                "speaker_id": sp_bucket,
                "system_id": "-",
                "scam_label": "",
            })
    return split_rows_by_speaker(manifest)


def _load_fleurs_speaker_map(hf_code: str, subset: str) -> dict[str, str]:
    tsv_url = f"{HF}/google/fleurs/resolve/main/data/{hf_code}/{subset}.tsv"
    sp_map: dict[str, str] = {}
    try:
        r = requests.get(tsv_url, timeout=30)
        if r.ok:
            for line in r.text.splitlines():
                parts = line.split("\t")
                if len(parts) >= 2:
                    sp_map[parts[1].strip()] = parts[0].strip()
    except Exception:
        pass
    return sp_map


def add_fleurs(code: str, n: int, out_dir: Path) -> list[dict]:
    print(f"\n=== FLEURS {code} (real) ===")
    hf_code = {"hi": "hi_in", "gu": "gu_in"}.get(code, code)
    outdir = out_dir / f"fleurs_{code}"
    outdir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    for subset in ("dev", "test"):
        if len(manifest) >= n:
            break
        sp_map = _load_fleurs_speaker_map(hf_code, subset)
        url = f"{HF}/google/fleurs/resolve/main/data/{hf_code}/audio/{subset}.tar.gz"
        archive = out_dir / f"fleurs_{code}_{subset}.tar.gz"
        download_file(url, archive)
        with tarfile.open(archive, "r:gz") as tf:
            members = [
                m
                for m in tf.getmembers()
                if m.isfile() and m.name.lower().endswith((".wav", ".flac", ".mp3"))
            ]
            print(f"  {subset}: {len(members)} audio files in archive")
            for m in members:
                if len(manifest) >= n:
                    break
                f_data = tf.extractfile(m)
                if f_data is None:
                    continue
                wav = segment_bytes(f_data.read())
                idx = len(manifest)
                name = f"{code}_{idx}.wav"
                (outdir / name).write_bytes(wav)
                base_name = Path(m.name).name
                sp_id = sp_map.get(base_name, f"{code}_{subset}_{idx // 10}")
                manifest.append({
                    "path": (Path(f"fleurs_{code}") / name).as_posix(),
                    "label": 0,
                    "language": code,
                    "source": "FLEURS",
                    "speaker_id": sp_id,
                    "system_id": "-",
                    "scam_label": "",
                })
    return split_rows_by_speaker(manifest)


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
            members = [
                m
                for m in tf.getmembers()
                if m.isfile() and m.name.lower().endswith((".wav", ".flac", ".mp3", ".m4a"))
            ]
            print(f"  {fname}: {len(members)} audio files")
            for i, m in enumerate(members[:n]):
                try:
                    f_data = tf.extractfile(m)
                    if f_data is None:
                        continue
                    wav = segment_bytes(f_data.read())
                except Exception:
                    continue
                name = f"{'scam' if scam else 'nonscam'}_{i}.wav"
                (outdir / name).write_bytes(wav)
                call_id = hashlib.md5(m.name.encode("utf-8")).hexdigest()[:10]
                manifest.append({
                    "path": (Path(outdir.name) / name).as_posix(),
                    "label": 0,
                    "language": "en",
                    "source": "scam_calls",
                    "speaker_id": f"yt_{call_id}",
                    "system_id": "-",
                    "scam_label": scam,
                })
    return split_rows_by_speaker(manifest)


def verify_no_speaker_leakage(rows: list[dict]) -> None:
    by_split: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for r in rows:
        sp = str(r.get("speaker_id") or "").strip()
        if sp and sp != "unknown":
            by_split[r["split"]].add((r["source"], sp))
    tr_te = by_split["train"] & by_split["test"]
    tr_va = by_split["train"] & by_split["validation"]
    if tr_te or tr_va:
        raise RuntimeError(
            f"Speaker leakage detected! train&test={tr_te}, train&val={tr_va}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/multilingual")
    ap.add_argument("--asvspoof-manifest", default="data/asvspoof2019/manifest.csv")
    ap.add_argument("--per-lang", type=int, default=600)
    ap.add_argument("--indictts-per-lang", type=int, default=300)
    ap.add_argument("--scam-per-class", type=int, default=200)
    ap.add_argument("--skip-scam", action="store_true")
    ap.add_argument(
        "--indic-parquet-dir",
        default=None,
        help="Optional directory containing hindi.parquet / gujarati.parquet shards.",
    )
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir = (
        Path(args.indic_parquet_dir)
        if args.indic_parquet_dir
        else Path("data/cache/indic_parquet")
    )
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
                norm = r["path"].replace("\\", "/")
                if not norm.startswith("../asvspoof2019/"):
                    norm = (Path("../asvspoof2019") / norm).as_posix()
                r["path"] = norm
                all_rows.append({k: r.get(k, "") for k in FIELDS})

    non_asv_rows: list[dict] = []
    for lang, code in [("Hindi", "hi"), ("Gujarati", "gu")]:
        non_asv_rows += add_indic_synth(lang, code, args.per_lang, out_dir, parquet_dir)
        non_asv_rows += add_fleurs(code, max(200, args.per_lang // 2), out_dir)
        if args.indictts_per_lang > 0:
            non_asv_rows += add_indic_tts_real(code, args.indictts_per_lang, out_dir)

    if not args.skip_scam and args.scam_per_class > 0:
        non_asv_rows += add_scam_calls(args.scam_per_class, out_dir)

    all_rows += split_rows_by_speaker(non_asv_rows)
    verify_no_speaker_leakage(all_rows)

    mpath = out_dir / "manifest.csv"
    with mpath.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nWrote {len(all_rows)} speaker-disjoint clips -> {mpath}")


if __name__ == "__main__":
    main()
