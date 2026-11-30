"""Evaluate an existing deepfake checkpoint on a manifest (no training).

Usage:
    python -m deepfake.eval_checkpoint \
        --manifest data/multilingual/manifest.csv \
        --checkpoint models/best_model10.pth
    python -m deepfake.eval_checkpoint \
        --manifest data/multilingual/manifest.csv \
        --checkpoint models/best_model_real.pth
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from deepfake.inference import DeepfakeDetector
from deepfake.train_real import ManifestDataset, report
from torch.utils.data import DataLoader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()

    mpath = Path(args.manifest)
    root = mpath.parent
    with mpath.open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    print(f"{args.checkpoint}: {len(rows)} {args.split} clips")

    cache = Path(args.cache_dir) if args.cache_dir else None
    ds = ManifestDataset(rows, root, cache)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    det = DeepfakeDetector(checkpoint_path=args.checkpoint, device="cpu")
    det.model.eval()
    scores = []
    with torch.no_grad():
        for xb, _ in loader:
            scores.append(torch.sigmoid(det.model(xb)).cpu().numpy().ravel())
    p = np.concatenate(scores)
    y = np.array([int(r["label"]) for r in rows])
    overall, thr = report("ALL", y, p)
    for field in ("language", "source", "system_id"):
        for value in sorted({r.get(field, "") for r in rows}):
            idx = [i for i, r in enumerate(rows) if r.get(field, "") == value]
            if len(idx) > 20:
                report(f"{field}={value}", y[idx], p[idx])
    print(f"OVERALL_EER={overall*100:.2f}% (thr={thr:.3f})")


if __name__ == "__main__":
    main()
