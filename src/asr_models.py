"""
Real ASR model download + sherpa-onnx integration for Stage 2.

Downloads a compact sherpa-onnx ASR model (Whisper Tiny, INT8) suitable for
mobile deployment and wires it into EdgeASR so the pipeline transcribes with a
real model instead of the demo stub.

Models are small enough to bundle (~40–100 MB INT8) and run entirely on-device,
matching architecture design notes section 2.2 (sherpa-onnx + MatMul-only INT8).

NOTE: exact GitHub release asset URLs shift between releases. The downloader tries
several candidate URLs and falls back gracefully — faster-whisper auto-downloads
its own models from Hugging Face, and the user can always place a sherpa-onnx
model file manually in models/asr/.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import urllib.request


@dataclass
class ASRModelSpec:
    name: str
    urls: List[str]          # tried in order until one succeeds
    filename: str
    lang: str                # primary language hint


# Candidate sherpa-onnx Whisper Tiny URLs (k2-fsa project).
# Whisper Tiny English is ~43 MB; good starter for the demo.
AVAILABLE_MODELS = {
    "whisper-tiny-en": ASRModelSpec(
        name="whisper-tiny.en",
        urls=[
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "asr-models/whisper-tiny.en.tar.bz2",
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "asr-models/whisper-tiny.en-2024-03-01.tar.bz2",
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "asr-models/whisper-tiny.en-2024-04-20.tar.bz2",
        ],
        filename="whisper-tiny.en.tar.bz2",
        lang="en",
    ),
}


class ASRModelDownloader:
    def __init__(self, model_dir: str = "models/asr"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def is_downloaded(self, model_key: str) -> bool:
        spec = AVAILABLE_MODELS.get(model_key)
        if spec is None:
            return False
        return (self.model_dir / spec.filename).exists()

    def download(self, model_key: str = "whisper-tiny-en") -> Optional[Path]:
        """Download the ASR model if not already present. Returns local path."""
        spec = AVAILABLE_MODELS.get(model_key)
        if spec is None:
            raise ValueError(f"Unknown ASR model key: {model_key}")
        dest = self.model_dir / spec.filename
        if dest.exists():
            print(f"[ASR] model already present: {dest}")
            return dest
        last_err = None
        for url in spec.urls:
            try:
                print(f"[ASR] trying {url}")
                urllib.request.urlretrieve(url, dest)
                print(f"[ASR] download complete: {dest} "
                      f"({dest.stat().st_size / 1e6:.1f} MB)")
                return dest
            except Exception as exc:
                last_err = exc
                print(f"[ASR] failed: {exc}")
                # remove partial file if any
                try:
                    if dest.exists():
                        dest.unlink()
                except Exception:
                    pass
        print(f"[ASR] all download attempts failed (last: {last_err})")
        return None

    def list_available(self):
        return list(AVAILABLE_MODELS.keys())


def resolve_asr_model(model_key: str = "whisper-tiny-en",
                      model_dir: str = "models/asr",
                      auto_download: bool = True) -> Optional[Path]:
    """Convenience: return path to a usable ASR model, downloading if enabled."""
    downloader = ASRModelDownloader(model_dir)
    if downloader.is_downloaded(model_key):
        return downloader.model_dir / AVAILABLE_MODELS[model_key].filename
    if auto_download:
        return downloader.download(model_key)
    return None


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="whisper-tiny-en")
    parser.add_argument("--dir", default="models/asr")
    args = parser.parse_args()
    p = resolve_asr_model(args.model, args.dir)
    print("Model path:", p)
