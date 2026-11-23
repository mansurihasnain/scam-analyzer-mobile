"""
Train the audio deepfake detector (CRNNWithAttn: ResNet18 + Bi-GRU + attention).

Generates a synthetic real/fake dataset and saves models/best_model10.pth so the
pipeline's Stage 1A deepfake spoof score works with real trained weights.

Real class:  harmonic speech-like audio (formants + natural amplitude modulation).
Fake class:  vocoded/robotic audio (flat spectrum, metallic amplitude modulation,
             narrower bandwidth) — mimics neural-vocoder / TTS artifacts.

Run:
    python src/deepfake/training.py --epochs 5 --samples 600
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Keep CPU thread/memory usage bounded on constrained machines.
torch.set_num_threads(2)

try:
    from .models import CRNNWithAttn
    from .preprocess import preprocess_waveform
except ImportError:  # allow running as a standalone script
    import sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parents[2]))
    from deepfake.models import CRNNWithAttn
    from deepfake.preprocess import preprocess_waveform

SAMPLE_RATE = 16000
SEGMENT_SECONDS = 4.0
SEGMENT_SAMPLES = int(SAMPLE_RATE * SEGMENT_SECONDS)


# ---------------------------------------------------------------------------
# Synthetic waveform generation
# ---------------------------------------------------------------------------


def _formants(f0: float, sr: int, n: int) -> np.ndarray:
    """Sum of harmonics with decaying amplitudes — speech-like timbre."""
    t = np.arange(n) / sr
    sig = np.zeros(n)
    for h in range(1, 9):
        amp = 1.0 / (h ** 0.7)
        sig += amp * np.sin(2 * math.pi * f0 * h * t)
    return sig


def _envelope(n: int, sr: int, syllable_rate: float = 4.5) -> np.ndarray:
    """Slow amplitude modulation resembling speech syllables."""
    t = np.arange(n) / sr
    env = 0.5 + 0.5 * np.sin(2 * math.pi * syllable_rate * t)
    env += 0.15 * np.sin(2 * math.pi * syllable_rate * 2 * t + 1.0)
    return np.clip(env, 0.05, 1.0)


def generate_real(n_samples: int, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Speech-like (real human) waveforms."""
    out = np.zeros((n_samples, SEGMENT_SAMPLES), dtype=np.float32)
    for i in range(n_samples):
        f0 = np.random.uniform(85, 260)  # adult speaking fundamental
        sig = _formants(f0, sr, SEGMENT_SAMPLES)
        # add a second formant region + breath noise
        sig += 0.25 * _formants(f0 * 1.6, sr, SEGMENT_SAMPLES)
        sig += 0.02 * np.random.randn(SEGMENT_SAMPLES)
        sig *= _envelope(SEGMENT_SAMPLES, sr)
        # slight random gain & optional low-pass (telephony-ish)
        sig *= np.random.uniform(0.5, 1.0)
        if np.random.rand() < 0.4:
            from scipy.signal import butter, sosfilt
            sos = butter(4, 3400, btype="low", fs=sr, output="sos")
            sig = sosfilt(sos, sig)
        out[i] = sig
    # normalize
    out = out / (np.abs(out).max(axis=1, keepdims=True) + 1e-9) * 0.9
    return out


def generate_fake(n_samples: int, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Vocoded / TTS-like (fake) waveforms: metallic, flat spectrum.

    NOTE: this synthetic generator is only an integration demo. It uses a
    strong 12-28 Hz metallic AM artifact, which is NOT how real neural
    voice clones sound (see README dataset diagnosis).
    """
    out = np.zeros((n_samples, SEGMENT_SAMPLES), dtype=np.float32)
    t = np.arange(SEGMENT_SAMPLES) / sr
    for i in range(n_samples):
        f0 = np.random.uniform(100, 220)
        # fewer harmonics, steeper decay -> robotic timbre
        sig = _formants(f0, sr, SEGMENT_SAMPLES) * 0.5
        sig += 0.3 * np.sin(2 * math.pi * f0 * 3 * t)
        # metallic amplitude modulation (voder artifact)
        sig *= 0.5 + 0.5 * np.sin(2 * math.pi * np.random.uniform(12, 28) * t)
        sig += 0.04 * np.random.randn(SEGMENT_SAMPLES)
        sig *= _envelope(SEGMENT_SAMPLES, sr, syllable_rate=np.random.uniform(3, 6))
        sig *= np.random.uniform(0.5, 1.0)
        out[i] = sig
    out = out / (np.abs(out).max(axis=1, keepdims=True) + 1e-9) * 0.9
    return out


def augment(waveform: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """On-the-fly channel/level augmentation to break spectral shortcuts.

    Applies a random subset of: circular time shift, gain (including very quiet
    levels), additive noise at 10-30 dB SNR, telephony 3.4 kHz low-pass and an
    8 kHz round-trip resample. Peak normalization happens in preprocess_waveform.
    """
    w = waveform.copy()
    if np.random.rand() < 0.7:
        w = np.roll(w, int(np.random.uniform(-0.3, 0.3) * sr))
    if np.random.rand() < 0.8:
        w = w * np.random.uniform(0.05, 2.0)
    if np.random.rand() < 0.7:
        rms = np.sqrt(np.mean(w ** 2)) + 1e-9
        noise = np.random.randn(len(w)).astype(np.float32)
        noise *= rms / (10 ** (np.random.uniform(10, 30) / 20)) / (
            np.sqrt(np.mean(noise ** 2)) + 1e-9
        )
        w = w + noise
    if np.random.rand() < 0.4:
        sos = butter(4, 3400, btype="low", fs=sr, output="sos")
        w = sosfilt(sos, w)
    if np.random.rand() < 0.3:
        w = resample_poly(resample_poly(w, 1, 2), 2, 1)
    return w.astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------


def build_dataset(n_real: int, n_fake: int, sr: int = SAMPLE_RATE):
    X_real = generate_real(n_real, sr)
    X_fake = generate_fake(n_fake, sr)
    X = np.vstack([X_real, X_fake]).astype(np.float32)
    y = np.hstack([np.zeros(n_real), np.ones(n_fake)]).astype(np.float32)  # 0 real, 1 fake
    perm = np.random.permutation(len(X))
    return X[perm], y[perm]


def waveforms_to_tensors(X: np.ndarray, sr: int):
    """Convert raw waveforms to preprocessed Mel tensors [N, 2, F, T]."""
    tensors = []
    for w in X:
        t = torch.from_numpy(w.copy()).float()
        spec = preprocess_waveform(t, sr)  # [1, 2, F, T]
        tensors.append(spec.squeeze(0))
    return torch.stack(tensors)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(epochs: int = 5, samples_per_class: int = 400, batch_size: int = 16,
          lr: float = 1e-3, seed: int = 42, out_path: str = "models/best_model10.pth"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    X, y = build_dataset(samples_per_class, samples_per_class)
    # Original + one augmented copy per clip: channel/level variation breaks the
    # single-feature shortcut and doubles the effective training set while
    # keeping memory usage modest (the 4 s Mel tensors are large).
    X_aug = np.vstack([X, np.array([augment(w, SAMPLE_RATE) for w in X])]).astype(np.float32)
    y_aug = np.tile(y, 2)
    X_t = waveforms_to_tensors(X_aug, SAMPLE_RATE)
    y_t = torch.from_numpy(y_aug).float().unsqueeze(1)

    n_train = int(0.8 * len(X_t))
    train_ds = TensorDataset(X_t[:n_train], y_t[:n_train])
    val_ds = TensorDataset(X_t[n_train:], y_t[n_train:])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = CRNNWithAttn(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        correct = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = (torch.sigmoid(model(xb)) > 0.5).float()
                correct += (preds == yb).sum().item()
        val_acc = correct / len(val_loader.dataset)

        print(f"Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), out_path)
            print(f"  -> saved best checkpoint to {out_path} (val_acc={val_acc:.4f})")

    print(f"\nTraining complete. Best val_acc={best_val_acc:.4f}")
    print(f"Checkpoint: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--samples-per-class", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="models/best_model10.pth")
    args = parser.parse_args()
    train(epochs=args.epochs, samples_per_class=args.samples_per_class,
          batch_size=args.batch_size, lr=args.lr, seed=args.seed, out_path=args.out)
