"""
Real ASR model download + extraction for Stage 2 (sherpa-onnx).

Downloads and extracts a compact sherpa-onnx Whisper Tiny INT8 model suitable
for mobile deployment and returns the extracted directory containing
encoder*.onnx, decoder*.onnx, and tokens.txt.
"""

from __future__ import annotations

import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class ASRModelSpec:
    name: str
    urls: List[str]
    filename: str
    lang: str


AVAILABLE_MODELS = {
    "whisper-tiny-en": ASRModelSpec(
        name="whisper-tiny.en",
        urls=[
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2",
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "asr-models/whisper-tiny.en.tar.bz2",
        ],
        filename="sherpa-onnx-whisper-tiny.en.tar.bz2",
        lang="en",
    ),
    "whisper-tiny": ASRModelSpec(
        name="whisper-tiny",
        urls=[
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "asr-models/sherpa-onnx-whisper-tiny.tar.bz2",
        ],
        filename="sherpa-onnx-whisper-tiny.tar.bz2",
        lang="auto",
    ),
}


def _find_extracted_model_dir(root: Path) -> Optional[Path]:
    """Locate a directory inside ``root`` containing Whisper ONNX files."""
    for tokens in root.rglob("tokens.txt"):
        parent = tokens.parent
        encoders = list(parent.glob("*encoder*.onnx"))
        decoders = list(parent.glob("*decoder*.onnx"))
        if encoders and decoders:
            return parent
    return None


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            target = (dest_dir / member.name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise RuntimeError(f"Unsafe path in archive: {member.name}")
        tf.extractall(dest_dir)


class ASRModelDownloader:
    def __init__(self, model_dir: str = "models/asr"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def extracted_dir(self, model_key: str) -> Optional[Path]:
        spec = AVAILABLE_MODELS.get(model_key)
        if spec is None:
            return None
        target = self.model_dir / spec.name
        if target.is_dir():
            found = _find_extracted_model_dir(target)
            if found is not None:
                return found
        return _find_extracted_model_dir(self.model_dir)

    def is_downloaded(self, model_key: str) -> bool:
        return self.extracted_dir(model_key) is not None

    def download(self, model_key: str = "whisper-tiny-en") -> Optional[Path]:
        """Download and extract the ASR model if not already present."""
        spec = AVAILABLE_MODELS.get(model_key)
        if spec is None:
            raise ValueError(f"Unknown ASR model key: {model_key}")
        existing = self.extracted_dir(model_key)
        if existing is not None:
            return existing

        archive = self.model_dir / spec.filename
        extract_target = self.model_dir / spec.name
        extract_target.mkdir(parents=True, exist_ok=True)

        if not archive.exists():
            last_err = None
            for url in spec.urls:
                try:
                    print(f"[ASR] trying {url}")
                    urllib.request.urlretrieve(url, archive)
                    print(
                        f"[ASR] download complete: {archive} "
                        f"({archive.stat().st_size / 1e6:.1f} MB)"
                    )
                    break
                except Exception as exc:
                    last_err = exc
                    print(f"[ASR] failed: {exc}")
                    if archive.exists():
                        archive.unlink(missing_ok=True)
            else:
                print(f"[ASR] all download attempts failed (last: {last_err})")
                return None

        try:
            _safe_extract_tar(archive, extract_target)
        except Exception as exc:
            print(f"[ASR] extraction failed: {exc}")
            return None

        return self.extracted_dir(model_key)

    def list_available(self) -> List[str]:
        return list(AVAILABLE_MODELS.keys())


def resolve_asr_model(
    model_key: str = "whisper-tiny-en",
    model_dir: str = "models/asr",
    auto_download: bool = True,
) -> Optional[Path]:
    """Return directory path to an extracted sherpa-onnx ASR model, if available."""
    downloader = ASRModelDownloader(model_dir)
    found = downloader.extracted_dir(model_key)
    if found is not None:
        return found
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
