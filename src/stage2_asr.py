"""
Stage 2 — Code-Switched & Multilingual Edge ASR.

Supports:
  1. sherpa-onnx offline Whisper recognizer (when enabled & installed).
  2. faster-whisper INT8 CPU recognizer (default).
  3. Explicit demo stub (ONLY when force_stub=True, or allow_stub_fallback=True
     if no ASR package is installed).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from asr_models import resolve_asr_model
from stage1_acoustic import SpeakerSegment


@dataclass
class ASRResult:
    segments: List[SpeakerSegment]
    language: str
    rtf: Optional[float] = None
    backend: str = "unknown"


class EdgeASR:
    def __init__(
        self,
        model_name: str = "tiny.en",
        language: Optional[str] = None,
        use_sherpa: bool = False,
        auto_download: bool = True,
        asr_model_dir: str = "models/asr",
        force_stub: bool = False,
        allow_stub_fallback: bool = False,
    ):
        self.model_name = model_name
        self.language = language  # e.g. "en", "hi", "gu", None (auto)
        self.use_sherpa = use_sherpa
        self.auto_download = auto_download
        self.asr_model_dir = asr_model_dir
        self.force_stub = force_stub
        self.allow_stub_fallback = allow_stub_fallback
        self._model = None
        self._backend: Optional[str] = None  # "sherpa" | "faster_whisper" | "stub" | "none"
        self._loaded = False
        self._load_lock = threading.Lock()
        self._stub_counter = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            if self.force_stub:
                self._model = None
                self._backend = "stub"
                self._loaded = True
                return
            if self.use_sherpa:
                self._try_load_sherpa()
            if self._model is None:
                self._load_fallback()
            self._loaded = True

    def _try_load_sherpa(self) -> None:
        key = "whisper-tiny-en" if "en" in self.model_name else "whisper-tiny"
        model_dir = resolve_asr_model(
            key, self.asr_model_dir, auto_download=self.auto_download
        )
        if model_dir is None:
            return
        try:
            import sherpa_onnx  # type: ignore

            encoders = sorted(Path(model_dir).glob("*encoder*.onnx"))
            decoders = sorted(Path(model_dir).glob("*decoder*.onnx"))
            tokens = Path(model_dir) / "tokens.txt"
            if not encoders or not decoders or not tokens.exists():
                return
            # Prefer INT8 weights if both quantized and fp32 exist
            enc = next((p for p in encoders if "int8" in p.name), encoders[0])
            dec = next((p for p in decoders if "int8" in p.name), decoders[0])
            self._model = sherpa_onnx.OfflineRecognizer.from_whisper(
                encoder=str(enc),
                decoder=str(dec),
                tokens=str(tokens),
                language=self.language or "en",
                task="transcribe",
                num_threads=2,
            )
            self._backend = "sherpa"
        except Exception:
            self._model = None

    def _load_fallback(self) -> None:
        try:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_name, device="cpu", compute_type="int8"
            )
            self._backend = "faster_whisper"
        except Exception:
            self._model = None
            self._backend = "stub" if self.allow_stub_fallback else "none"

    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        segments: List[SpeakerSegment],
        force_stub: Optional[bool] = None,
    ) -> ASRResult:
        use_stub = self.force_stub if force_stub is None else force_stub
        if use_stub:
            return self._transcribe_stub(segments)

        if not self._loaded:
            self.load()

        if not segments:
            return ASRResult(
                segments=segments,
                language=self.language or "en",
                rtf=0.0,
                backend=self.backend,
            )

        if self._model is not None:
            result = self._transcribe_model(waveform, sample_rate, segments)
            # Only inject demo stub text if explicitly requested; in production,
            # silence / non-speech audio must remain empty rather than fabricating
            # scam transcripts.
            if not any(seg.text.strip() for seg in result.segments) and self.allow_stub_fallback:
                return self._transcribe_stub(segments)
            return result

        if self.allow_stub_fallback:
            return self._transcribe_stub(segments)

        for seg in segments:
            seg.text = ""
        return ASRResult(
            segments=segments,
            language=self.language or "en",
            rtf=0.0,
            backend=self.backend,
        )

    def _transcribe_model(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        segments: List[SpeakerSegment],
    ) -> ASRResult:
        t0 = time.time()
        audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
        total_speech_dur = max(
            sum(max(s.end - s.start, 0.0) for s in segments), 1e-6
        )

        if self._backend == "sherpa":
            for seg in segments:
                s_idx = max(0, int(seg.start * sample_rate))
                e_idx = min(len(audio), int(seg.end * sample_rate))
                seg_audio = audio[s_idx:e_idx]
                if seg_audio.size == 0:
                    seg.text = ""
                    continue
                stream = self._model.create_stream()
                stream.accept_waveform(sample_rate, seg_audio)
                self._model.decode_stream(stream)
                seg.text = (getattr(stream.result, "text", "") or "").strip()
            rtf = (time.time() - t0) / total_speech_dur
            return ASRResult(
                segments=segments,
                language=self.language or "en",
                rtf=round(rtf, 4),
                backend="sherpa",
            )

        # faster_whisper backend
        kw = {"vad_filter": False, "word_timestamps": True}
        if self.language:
            kw["language"] = self.language
        segs, info = self._model.transcribe(audio, **kw)
        lang = getattr(info, "language", None) or (self.language or "en")

        seg_list = list(segs)
        for seg in segments:
            seg.text = ""

        # Prefer word-level alignment so long Whisper segments are split accurately
        # across VAD speaker turns without duplicating text.
        words_aligned = False
        per_seg_words: List[List[str]] = [[] for _ in segments]
        for st in seg_list:
            st_words = getattr(st, "words", None) or []
            if st_words:
                words_aligned = True
                for w in st_words:
                    mid = 0.5 * (float(w.start) + float(w.end))
                    best_idx = None
                    best_dist = float("inf")
                    for idx, seg in enumerate(segments):
                        if seg.start - 0.15 <= mid <= seg.end + 0.15:
                            dist = abs(mid - 0.5 * (seg.start + seg.end))
                            if dist < best_dist:
                                best_dist = dist
                                best_idx = idx
                    if best_idx is not None and w.word.strip():
                        per_seg_words[best_idx].append(w.word)

        if words_aligned:
            for idx, seg in enumerate(segments):
                seg.text = "".join(per_seg_words[idx]).strip()
        else:
            # Fallback (or mocked segments): assign each Whisper segment to the
            # single VAD segment with greatest temporal overlap, preserving order.
            per_seg_chunks: List[List[tuple[float, str]]] = [[] for _ in segments]
            for st in seg_list:
                txt = st.text.strip()
                if not txt:
                    continue
                best_idx = None
                best_overlap = 0.0
                for idx, seg in enumerate(segments):
                    overlap = min(seg.end, st.end) - max(seg.start, st.start)
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_idx = idx
                if best_idx is not None:
                    per_seg_chunks[best_idx].append((float(st.start), txt))
            for idx, seg in enumerate(segments):
                chunks = sorted(per_seg_chunks[idx], key=lambda item: item[0])
                seg.text = " ".join(txt for _, txt in chunks).strip()

        rtf = (time.time() - t0) / total_speech_dur
        return ASRResult(
            segments=segments,
            language=lang,
            rtf=round(rtf, 4),
            backend="faster_whisper",
        )

    def _transcribe_stub(self, segments: List[SpeakerSegment]) -> ASRResult:
        demo_utterances = [
            "This is Inspector Sharma from Mumbai Cyber Crime. A parcel with your Aadhaar was seized by Customs.",
            "This is under the Official Secrets Act. If you disconnect this Skype call or tell your family, local police will arrest you in 15 minutes.",
            "Transfer your funds to the RBI Supervision Account for 30-minute forensic verification, and we will issue a clearance certificate.",
            "I am trying to help you clear your name quietly, but you must not tell anyone.",
        ]
        for seg in segments:
            seg.text = demo_utterances[self._stub_counter % len(demo_utterances)]
            self._stub_counter += 1
        return ASRResult(segments=segments, language="en-hi", rtf=0.0, backend="stub")

    @property
    def backend(self) -> str:
        return self._backend or "none"
