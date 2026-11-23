"""
Streaming social-engineering detection pipeline.

Turns the four-stage gated funnel into a real-time preventive engine:

  * Ring buffer ingests 16 kHz mono PCM chunks from the mobile mic.
  * VAD gates on speech / silence (turn-based, not frame-by-frame).
  * When a caller turn ends (silence >= turn_silence_ms), the accumulated
    utterance is run through ASR → PII excision → semantic triage (Stage 3).
  * If calibrated risk >= tau (0.70), Stage 4 (cognitive SLM explainer) runs
    and a real-time alert is pushed to the mobile UI.
  * Below tau, a non-intrusive caution banner is shown (fast path).

Designed to run entirely on-device (Android via Chaquopy / embedded Python,
iOS via PythonKit, or a local WebSocket server for demos).
"""

from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from pipeline import ScamAnalyzerPipeline


@dataclass
class AudioChunk:
    samples: np.ndarray      # float32, 16 kHz mono
    timestamp_ms: float      # capture time
    sequence: int


@dataclass
class RealTimeAlert:
    kind: str                     # "caution" | "critical" | "benign"
    risk_score: int
    verdict: str
    phase: str                    # "fast_path" | "deep_path"
    tactics: List[dict]
    explanation: Optional[dict]   # Stage 4 cognitive card (deep path only)
    deepfake: Optional[dict]
    timestamp_ms: float
    raw_json: str


class TurnDetector:
    """
    Voice-activity turn detector.

    Accumulates speech frames and emits a completed utterance when silence
    exceeds the turn-silence threshold (default 600 ms). Uses an energy-based
    VAD fallback so it runs without ONNX weights; production can plug in
    Silero VAD via sherpa-onnx.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        turn_silence_ms: int = 600,
        min_speech_ms: int = 400,
        energy_threshold: float = 0.02,
    ):
        self.sample_rate = sample_rate
        self.frame_samples = sample_rate * frame_ms // 1000
        self.turn_silence_frames = turn_silence_ms // frame_ms
        self.min_speech_frames = min_speech_ms // frame_ms
        self.energy_threshold = energy_threshold

        self._buffer: List[np.ndarray] = []
        self._silent_frames = 0
        self._speech_frames = 0
        self._in_speech = False

    def feed(self, samples: np.ndarray) -> Optional[np.ndarray]:
        """
        Feed a chunk of PCM. Returns a completed utterance (np.ndarray) when a
        turn ends, else None.
        """
        # Process in fixed frames
        offset = 0
        utterance = None
        while offset + self.frame_samples <= len(samples):
            frame = samples[offset : offset + self.frame_samples]
            offset += self.frame_samples
            energy = float(np.sqrt(np.mean(frame ** 2)))
            is_speech = energy > self.energy_threshold

            if is_speech:
                self._buffer.append(frame.copy())
                self._speech_frames += 1
                self._silent_frames = 0
                self._in_speech = True
            else:
                self._silent_frames += 1
                # Keep short silences inside the utterance: Stage 1 VAD uses them
                # to split the turn into separate speaker segments.
                if self._in_speech:
                    self._buffer.append(frame.copy())
                if self._in_speech and self._silent_frames >= self.turn_silence_frames:
                    if self._speech_frames >= self.min_speech_frames and self._buffer:
                        utterance = np.concatenate(self._buffer)
                    self._reset()
        return utterance

    def flush(self) -> Optional[np.ndarray]:
        """Return any buffered speech as a final utterance (call at stream end)."""
        if self._buffer and self._speech_frames >= self.min_speech_frames:
            utterance = np.concatenate(self._buffer)
            self._reset()
            return utterance
        self._reset()
        return None

    def _reset(self):
        self._buffer = []
        self._silent_frames = 0
        self._speech_frames = 0
        self._in_speech = False


class StreamingScamAnalyzer:
    """
    Real-time streaming analyzer.

    Usage:
        analyzer = StreamingScamAnalyzer(sample_rate=16000, tau=0.70)
        analyzer.set_alert_callback(my_callback)
        analyzer.feed_audio(pcm_chunk, timestamp_ms)
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        tau: float = 0.70,
        deepfake_checkpoint: Optional[str] = None,
        deepfake_device: str = "cpu",
        asr_model: str = "tiny.en",
        asr_auto_download: bool = True,
        asr_model_dir: str = "models/asr",
        turn_silence_ms: int = 600,
        enable_deepfake: bool = True,
    ):
        self.sample_rate = sample_rate
        self.turn_detector = TurnDetector(
            sample_rate=sample_rate,
            turn_silence_ms=turn_silence_ms,
        )
        self.alert_callback: Optional[Callable[[RealTimeAlert], None]] = None

        # Underlying four-stage pipeline (reused per utterance)
        self._pipeline = ScamAnalyzerPipeline(
            sample_rate=sample_rate,
            tau=tau,
            deepfake_checkpoint=deepfake_checkpoint,
            deepfake_device=deepfake_device,
            asr_model=asr_model,
            asr_auto_download=asr_auto_download,
            asr_model_dir=asr_model_dir,
            slm_backend=None,   # template explainer (works offline)
            slm_model_path=None,
        )
        self._enable_deepfake = enable_deepfake
        self._lock = threading.Lock()
        self._stats = {
            "utterances": 0,
            "critical_alerts": 0,
            "caution_alerts": 0,
            "last_risk": 0.0,
        }

    # ------------------------------------------------------------------
    # Callback
    # ------------------------------------------------------------------

    def set_alert_callback(self, cb: Callable[[RealTimeAlert], None]) -> None:
        self.alert_callback = cb

    def _emit(self, alert: RealTimeAlert) -> None:
        self._stats["utterances"] += 1
        if alert.kind == "critical":
            self._stats["critical_alerts"] += 1
        elif alert.kind == "caution":
            self._stats["caution_alerts"] += 1
        self._stats["last_risk"] = alert.risk_score / 100.0
        if self.alert_callback:
            self.alert_callback(alert)

    # ------------------------------------------------------------------
    # Audio ingestion
    # ------------------------------------------------------------------

    def feed_audio(
        self,
        samples: np.ndarray,
        timestamp_ms: Optional[float] = None,
    ) -> Optional[RealTimeAlert]:
        """
        Feed a PCM chunk (float32, 16 kHz mono). When a caller turn completes,
        the pipeline runs and an alert is emitted via callback. Returns the
        alert if one was produced this call, else None.
        """
        if samples.dtype != np.float32:
            samples = samples.astype(np.float32)
        if timestamp_ms is None:
            timestamp_ms = time.time() * 1000.0

        utterance = self.turn_detector.feed(samples)
        if utterance is None:
            return None

        return self._analyze_utterance(utterance, timestamp_ms)

    def finish_stream(self) -> Optional[RealTimeAlert]:
        """Call when the audio stream ends to flush any remaining utterance."""
        utterance = self.turn_detector.flush()
        if utterance is None:
            return None
        return self._analyze_utterance(utterance, time.time() * 1000.0)

    # ------------------------------------------------------------------
    # Core analysis (per utterance)
    # ------------------------------------------------------------------

    def _analyze_utterance(
        self,
        utterance: np.ndarray,
        timestamp_ms: float,
    ) -> RealTimeAlert:
        with self._lock:
            result = self._pipeline.analyze_waveform(
                utterance, self.sample_rate, run_deepfake=self._enable_deepfake
            )

        exp = result.explanation
        risk = exp.overall_risk_score
        tactics = [
            {
                "tactic": t.tactic,
                "confidence": t.confidence,
                "timestamp": t.timestamp,
                "quote": t.exact_quote,
                "explanation": t.psychological_explanation,
            }
            for t in exp.tactics_detected
        ]

        # Classify alert kind
        if result.escalated and risk >= 70:
            kind = "critical"
        elif risk >= 30:
            kind = "caution"
        else:
            kind = "benign"

        alert = RealTimeAlert(
            kind=kind,
            risk_score=risk,
            verdict=exp.threat_verdict,
            phase=exp.phase,
            tactics=tactics,
            explanation=None,  # populated below for deep path
            deepfake={
                "verdict": exp.deepfake_verdict,
                "score": exp.deepfake_spoof_score,
            },
            timestamp_ms=timestamp_ms,
            raw_json=exp.model_dump_json(),
        )

        # Deep path: attach full cognitive explanation card
        if result.escalated:
            alert.explanation = {
                "tactics": [
                    {
                        "tactic": t.tactic,
                        "confidence": t.confidence,
                        "timestamp": t.timestamp,
                        "exact_quote": t.exact_quote,
                        "psychological_explanation": t.psychological_explanation,
                    }
                    for t in exp.tactics_detected
                ],
                "reality_check_facts": exp.reality_check_facts,
                "recommended_verification_steps": exp.recommended_verification_steps,
                "threat_verdict": exp.threat_verdict,
            }

        self._emit(alert)
        return alert

    def stats(self) -> dict:
        return dict(self._stats)
