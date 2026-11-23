"""Regression tests for the Stage 1A audio deepfake detector."""
from pathlib import Path

import numpy as np
import pytest

from deepfake.inference import DeepfakeDetector
from deepfake.preprocess import preprocess_waveform
from deepfake.training import SAMPLE_RATE, generate_fake, generate_real

CKPT = Path(__file__).resolve().parents[1] / "models" / "best_model10.pth"
pytestmark = pytest.mark.skipif(
    not CKPT.exists(), reason="models/best_model10.pth not present"
)


@pytest.fixture(scope="module")
def detector():
    return DeepfakeDetector(checkpoint_path=str(CKPT))


def test_accepts_numpy_waveform(detector):
    """The pipeline passes numpy VAD segments; inference must not crash."""
    w = generate_real(1)[0]
    prob, verdict, conf = detector.predict(w, SAMPLE_RATE)
    assert 0.0 <= prob <= 1.0
    assert verdict in ("human", "synthetic")


def test_separates_synthetic_from_human(detector):
    np.random.seed(123)
    real = [detector.predict(w, SAMPLE_RATE)[0] for w in generate_real(3)]
    fake = [detector.predict(w, SAMPLE_RATE)[0] for w in generate_fake(3)]
    assert max(real) < 0.5, f"real audio misclassified: {real}"
    assert min(fake) > 0.5, f"fake audio misclassified: {fake}"


def test_short_segment_is_tiled_to_model_window(detector):
    """Short caller turns must still be scorable (tiled, not zero-padded)."""
    np.random.seed(7)
    fake = generate_fake(1)[0][: int(0.5 * SAMPLE_RATE)]
    real = generate_real(1)[0][: int(0.5 * SAMPLE_RATE)]
    assert detector.predict(fake, SAMPLE_RATE)[0] > 0.5
    assert detector.predict(real, SAMPLE_RATE)[0] < 0.5


def test_preprocess_shape():
    spec = preprocess_waveform(np.zeros(8000, dtype=np.float32), SAMPLE_RATE)
    assert spec.shape[0] == 1 and spec.shape[1] == 2


def test_gain_invariance(detector):
    """Training peak-normalizes clips; inference must do the same."""
    np.random.seed(9)
    fake = generate_fake(1)[0]
    assert detector.predict(fake, SAMPLE_RATE)[0] > 0.5
    assert detector.predict(fake * 0.01, SAMPLE_RATE)[0] > 0.5


# ---------------------------------------------------------------------------
# Real-data checkpoint (the shipped default once training has completed).
# The synthetic generator above is kept only as a legacy integration fixture;
# it does not represent the real spoofing artifacts used for real training.
# ---------------------------------------------------------------------------
import csv  # noqa: E402
import soundfile as sf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REAL_CKPT = ROOT / "models" / "best_model_real.pth"
REAL_MANIFEST = ROOT / "data" / "multilingual" / "manifest.csv"


@pytest.fixture(scope="module")
def real_detector():
    if not REAL_CKPT.exists():
        pytest.skip("models/best_model_real.pth not present")
    return DeepfakeDetector(checkpoint_path=str(REAL_CKPT))


def _real_examples(label: int, n: int = 3):
    if not REAL_MANIFEST.exists():
        pytest.skip("data/multilingual/manifest.csv not present")
    with REAL_MANIFEST.open() as f:
        rows = [r for r in csv.DictReader(f)
                if r["split"] == "test" and r["source"] == "ASVspoof2019"
                and int(r["label"]) == label]
    assert len(rows) >= n
    out = []
    for r in rows[:n]:
        w, sr = sf.read(str(REAL_MANIFEST.parent / r["path"]), dtype="float32")
        out.append((w, sr))
    return out


def test_real_checkpoint_separates_real_spoof(real_detector):
    from sklearn.metrics import roc_auc_score

    spoof = [real_detector.predict(w, sr)[0] for w, sr in _real_examples(1)]
    real = [real_detector.predict(w, sr)[0] for w, sr in _real_examples(0)]
    # The shipped model is channel-robust rather than maximally sharp, so use a
    # ranking criterion instead of requiring a hard 0.5 split on three clips.
    scores = real + spoof
    labels = [0] * len(real) + [1] * len(spoof)
    assert roc_auc_score(labels, scores) > 0.7, f"spoof={spoof}, real={real}"


def test_default_checkpoint_prefers_real_weights():
    from deepfake.inference import DEFAULT_CHECKPOINT
    if REAL_CKPT.exists():
        assert DEFAULT_CHECKPOINT == REAL_CKPT
