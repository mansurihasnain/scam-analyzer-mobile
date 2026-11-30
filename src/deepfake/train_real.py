"""Train the deepfake detector on real (ASVspoof / IndicSynth / IndicTTS / FLEURS) audio.

The manifest CSV is produced by deepfake.real_dataset and/or
deepfake.multilingual_dataset and has at least:
    path, label (0=bonafide, 1=spoof), split (train/validation/test)
Optional columns: language, source, speaker_id, system_id, scam_label.

Includes:
  * Silence trimming + telephone-channel + G.711 mu-law codec augmentation
  * Mild SpecAugment frequency/time masking to suppress corpus-band shortcuts
  * Class-balanced BCEWithLogitsLoss + AdamW + CosineAnnealingLR
  * Validation EER + calibrated sidecar metadata (<out>.meta.json)

Usage:
    python -m deepfake.train_real \
        --manifest data/multilingual/manifest.csv \
        --augment --epochs 8 --out models/best_model_real.pth
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

from deepfake.models import CRNNWithAttn
from deepfake.preprocess import preprocess_waveform
from deepfake.real_dataset import trim_silence

torch.set_num_threads(4)


def seed_worker(worker_id):
    """Give each DataLoader worker an independent augmentation RNG."""
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "rng"):
        info.dataset.rng = np.random.default_rng(1234 + worker_id)


def _mulaw_roundtrip(w: np.ndarray, mu: int = 255) -> np.ndarray:
    """Simulate G.711 telephony mu-law 8-bit quantization."""
    peak = float(np.max(np.abs(w))) + 1e-8
    x = np.clip(w / peak, -1.0, 1.0)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((y + 1.0) * 127.5) / 127.5 - 1.0
    recon = np.sign(q) * (1.0 / mu) * ((1.0 + mu) ** np.abs(q) - 1.0)
    return (recon * peak).astype(np.float32)


def augment_waveform(w: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Telephone-channel, codec, and room-reverb augmentation."""
    import scipy.signal as sig

    w = trim_silence(w.astype(np.float32).copy())
    if rng.random() < 0.5:
        shift = int(rng.uniform(-0.2, 0.2) * len(w))
        w = np.roll(w, shift)

    # Mild echo / room reflection
    if rng.random() < 0.35 and len(w) > int(0.05 * sr):
        delay = int(rng.uniform(0.01, 0.04) * sr)
        atten = float(rng.uniform(0.1, 0.3))
        echo = np.zeros_like(w)
        echo[delay:] = w[:-delay] * atten
        w = w + echo

    rms = float(np.sqrt(np.mean(w ** 2)) + 1e-8)
    if rng.random() < 0.75:
        snr = rng.uniform(8, 30)
        noise = rng.standard_normal(len(w)).astype(np.float32)
        noise *= rms / (10 ** (snr / 20)) / (float(np.sqrt(np.mean(noise ** 2))) + 1e-8)
        w = w + noise

    if rng.random() < 0.45:
        sos = sig.butter(4, [300, 3400], btype="bandpass", fs=sr, output="sos")
        w = sig.sosfiltfilt(sos, w).astype(np.float32)
    elif rng.random() < 0.45:
        sos = sig.butter(4, 3400, btype="lowpass", fs=sr, output="sos")
        w = sig.sosfiltfilt(sos, w).astype(np.float32)

    if rng.random() < 0.35:
        w = _mulaw_roundtrip(w)

    if rng.random() < 0.35:
        target = int(rng.choice([8000, 16000]))
        if target != sr:
            w = sig.resample_poly(w, target, sr).astype(np.float32)
            w = sig.resample_poly(w, sr, target).astype(np.float32)
    return w


def _spec_augment(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Apply light frequency & time masking on [2, F, T] dB Mel tensor."""
    _, n_mels, n_frames = x.shape
    out = x.clone()
    fill = float(out.mean())
    if rng.random() < 0.6 and n_mels > 8:
        f_width = int(rng.integers(2, min(10, n_mels // 4)))
        f0 = int(rng.integers(0, max(1, n_mels - f_width)))
        out[:, f0 : f0 + f_width, :] = fill
    if rng.random() < 0.6 and n_frames > 16:
        t_width = int(rng.integers(4, min(32, n_frames // 5)))
        t0 = int(rng.integers(0, max(1, n_frames - t_width)))
        out[:, :, t0 : t0 + t_width] = fill
    return out


class ManifestDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        root: Path,
        cache_dir: Path | None = None,
        augment: bool = False,
        seed: int = 1234,
    ):
        self.rows = rows
        self.root = root
        self.cache_dir = cache_dir
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        rel_path = row["path"].replace("\\", "/")
        if self.augment:
            w, sr = sf.read(str(self.root / rel_path), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            w = augment_waveform(w, sr, self.rng)
            x = preprocess_waveform(torch.from_numpy(w), sr).squeeze(0)
            x = _spec_augment(x, self.rng)
            return x, float(int(row["label"]))

        key = rel_path.replace("/", "_") + ".pt"
        cache = self.cache_dir / key if self.cache_dir else None
        if cache is not None and cache.exists():
            x = torch.load(cache, map_location="cpu", weights_only=True)
        else:
            w, sr = sf.read(str(self.root / rel_path), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            x = preprocess_waveform(torch.from_numpy(w), sr).squeeze(0)
            if cache is not None:
                torch.save(x, cache)
        return x, float(int(row["label"]))


def eer(y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    fpr, tpr, thr = roc_curve(y, scores)
    fnr = 1 - tpr
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def scores_for(model, rows, root, device, cache_dir=None, num_workers=0):
    ds = ManifestDataset(rows, root, cache_dir)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=num_workers)
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in loader:
            out.append(torch.sigmoid(model(xb.to(device))).cpu().numpy().ravel())
    return np.concatenate(out)


def report(name: str, y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    if len(np.unique(y)) < 2:
        print(f"  {name:<24} n={len(y)} single-class mean_score={p.mean():.3f}")
        return 0.0, 0.5
    e, thr = eer(y, p)
    auc = roc_auc_score(y, p)
    y05 = (p >= 0.5).astype(int)
    yee = (p >= thr).astype(int)
    print(
        f"  {name:<24} EER={e*100:6.2f}% (thr={thr:.3f}) AUC={auc:.3f} "
        f"P/R/F1@0.5={precision_score(y, y05, zero_division=0):.3f}/"
        f"{recall_score(y, y05, zero_division=0):.3f}/"
        f"{f1_score(y, y05, zero_division=0):.3f}  "
        f"F1@EER={f1_score(y, yee, zero_division=0):.3f}"
    )
    return e, thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="models/best_model_real.pth")
    ap.add_argument("--holdout-source", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    args = ap.parse_args()

    mpath = Path(args.manifest)
    root = Path(args.root) if args.root else mpath.parent
    with mpath.open() as f:
        rows = list(csv.DictReader(f))
    splits = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
    print("manifest counts:", {k: len(v) for k, v in splits.items()})
    langs = sorted({r.get("language", "en") for r in rows})
    sources = sorted({r.get("source", "?") for r in rows})
    print("languages:", langs)
    print("sources:", {s: sum(1 for r in rows if r.get("source", "?") == s) for s in sources})

    train_rows = splits["train"]
    val_rows = splits["validation"]
    holdout_rows = []
    if args.holdout_source:
        holdout_rows = [r for r in rows if r.get("source") == args.holdout_source]
        train_rows = [r for r in train_rows if r.get("source") != args.holdout_source]
        val_rows = [r for r in val_rows if r.get("source") != args.holdout_source]
        print(f"holdout source '{args.holdout_source}': {len(holdout_rows)} clips ({len(train_rows)} train remain)")

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    train_ds = ManifestDataset(train_rows, root, cache_dir, augment=args.augment)
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
    )

    try:
        model = CRNNWithAttn(pretrained=not args.no_pretrained).to(device)
    except Exception:
        model = CRNNWithAttn(pretrained=False).to(device)

    n_pos = sum(1 for r in train_rows if int(r["label"]) == 1)
    n_neg = max(1, len(train_rows) - n_pos)
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)
    print(f"Training balance: neg={n_neg}, pos={n_pos}, pos_weight={pos_weight.item():.3f}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_eer, best_thr, best_epoch = 1.0, 0.5, 0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = criterion(model(xb.to(device)), yb.to(device).unsqueeze(1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += loss.item() * len(xb)
        scheduler.step()

        print(f"\nEpoch {ep}/{args.epochs} train_loss={total/len(train_ds):.4f}")
        ydev = np.array([int(r["label"]) for r in val_rows])
        pdev = scores_for(model, val_rows, root, device, cache_dir, args.num_workers)
        e, thr = report("validation/all", ydev, pdev)
        for lang in langs:
            idx = [i for i, r in enumerate(val_rows) if r.get("language", "en") == lang]
            if len(idx) > 20:
                report(f"validation/{lang}", ydev[idx], pdev[idx])
        if e < best_eer:
            best_eer, best_thr, best_epoch = e, thr, ep
            torch.save(model.state_dict(), out_path)
            print(f"  -> saved best checkpoint (EER={e*100:.2f}%, thr={thr:.3f})")

    print(f"\nBest validation EER={best_eer*100:.2f}% @ epoch {best_epoch} (thr={best_thr:.3f})")
    try:
        final_state = torch.load(out_path, map_location="cpu", weights_only=True)
    except TypeError:
        final_state = torch.load(out_path, map_location="cpu")
    model.load_state_dict(final_state)
    yte = np.array([int(r["label"]) for r in splits["test"]])
    pte = scores_for(model, splits["test"], root, device, cache_dir, args.num_workers)
    test_eer, test_thr = report("TEST/all", yte, pte)
    for lang in langs:
        idx = [i for i, r in enumerate(splits["test"]) if r.get("language", "en") == lang]
        if len(idx) > 20:
            report(f"TEST/{lang}", yte[idx], pte[idx])
    for src in sources:
        idx = [i for i, r in enumerate(splits["test"]) if r.get("source", "?") == src]
        if len(idx) > 20:
            report(f"TEST/source:{src}", yte[idx], pte[idx])
    if holdout_rows:
        yh = np.array([int(r["label"]) for r in holdout_rows])
        ph = scores_for(model, holdout_rows, root, device, cache_dir, args.num_workers)
        report(f"HOLDOUT/{args.holdout_source}", yh, ph)

    # Select F1-optimal threshold within [0.30, 0.70] on validation to avoid
    # extreme low-threshold false positives on real phone audio.
    ydev_best = np.array([int(r["label"]) for r in val_rows])
    pdev_best = scores_for(model, val_rows, root, device, cache_dir, args.num_workers)
    cal_thr, cal_f1 = 0.5, 0.0
    for cand in np.linspace(0.30, 0.70, 41):
        f1 = f1_score(ydev_best, (pdev_best >= cand).astype(int), zero_division=0)
        if f1 > cal_f1:
            cal_f1, cal_thr = float(f1), float(cand)

    meta_path = out_path.with_suffix(".meta.json")
    meta = {
        "val_eer": round(best_eer, 4),
        "val_eer_threshold": round(best_thr, 4),
        "calibrated_threshold": round(cal_thr, 4),
        "val_f1_at_calibrated": round(cal_f1, 4),
        "test_eer": round(test_eer, 4),
        "test_eer_threshold": round(test_thr, 4),
        "best_epoch": best_epoch,
        "augmented": bool(args.augment),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("checkpoint:", out_path, "| meta:", meta_path)


if __name__ == "__main__":
    main()
