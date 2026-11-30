"""
Inference wrapper for the audio deepfake detector.

Loads a trained CRNNWithAttn checkpoint (./models/best_model_real.pth by
default, falling back to the legacy best_model10.pth) and returns a spoof
probability for an isolated caller audio segment.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Tuple

import torch

from deepfake.models import CRNNWithAttn
from deepfake.preprocess import preprocess_waveform


def _resolve_models_dir() -> Path:
    if os.environ.get("SCAM_ANALYZER_MODELS_DIR"):
        return Path(os.environ["SCAM_ANALYZER_MODELS_DIR"]).expanduser().resolve()
    if os.environ.get("SCAM_ANALYZER_HOME"):
        return (Path(os.environ["SCAM_ANALYZER_HOME"]).expanduser() / "models").resolve()
    cwd_models = Path.cwd() / "models"
    if cwd_models.is_dir():
        return cwd_models.resolve()
    return (Path(__file__).resolve().parents[2] / "models").resolve()


_MODELS_DIR = _resolve_models_dir()
# Prefer the real-data checkpoint once it has been trained and installed.
DEFAULT_CHECKPOINT = (
    _MODELS_DIR / "best_model_real.pth"
    if (_MODELS_DIR / "best_model_real.pth").exists()
    else _MODELS_DIR / "best_model10.pth"
)


class DeepfakeDetector:
    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        device: str | torch.device = "cpu",
        threshold: Optional[float] = None,
    ):
        self.device = torch.device(device)
        self._explicit_threshold = threshold is not None
        self.threshold = float(threshold) if threshold is not None else 0.5
        self.model = CRNNWithAttn(pretrained=False).to(self.device)
        self.model.eval()
        self._loaded = False
        if checkpoint_path is not None:
            self.load(checkpoint_path)

    def load(self, checkpoint_path: str | Path) -> None:
        ckpt = Path(checkpoint_path)
        if not ckpt.exists():
            raise FileNotFoundError(
                f"Deepfake checkpoint not found: {ckpt}. "
                "Train one via deepfake.train_real or place a .pth at "
                "models/best_model_real.pth."
            )
        try:
            state = torch.load(ckpt, map_location=self.device, weights_only=True)
        except TypeError:  # torch < 2.0 does not accept weights_only
            state = torch.load(ckpt, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        self._loaded = True
        if not self._explicit_threshold:
            meta = ckpt.with_suffix(".meta.json")
            if meta.is_file():
                try:
                    info = json.loads(meta.read_text(encoding="utf-8"))
                    if "calibrated_threshold" in info:
                        self.threshold = float(info["calibrated_threshold"])
                    elif "val_eer_threshold" in info:
                        self.threshold = float(min(max(info["val_eer_threshold"], 0.30), 0.70))
                except Exception:
                    pass

    @torch.no_grad()
    def predict(
        self, waveform: torch.Tensor, sample_rate: int
    ) -> Tuple[float, str, float]:
        """
        Returns (spoof_probability, verdict, confidence).

        verdict in {"synthetic", "human"}.
        """
        # NOTE: training.py feeds the raw dB Mel spectrogram to the model, so no
        # ImageNet mean/std normalization must be applied here. Applying it
        # collapses every prediction to ~0.002 ("human") and breaks Stage 1A.
        x = preprocess_waveform(waveform, sample_rate).to(self.device)
        logit = self.model(x)
        prob = torch.sigmoid(logit).item()
        verdict = "synthetic" if prob >= self.threshold else "human"
        confidence = max(prob, 1.0 - prob)
        return prob, verdict, confidence

    @torch.no_grad()
    def predict_file(
        self, audio_file: str
    ) -> Tuple[float, str, float]:
        import torchaudio

        waveform, sr = torchaudio.load(audio_file, backend="soundfile")
        return self.predict(waveform, sr)
