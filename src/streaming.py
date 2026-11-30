"""
Streaming social-engineering detection pipeline.

Turns the four-stage gated funnel into a real-time preventive engine:
  * Remainder-safe frame buffering ingests 16 kHz mono PCM chunks.
  * VAD gates on speech / silence with max-utterance cap.
  * Completed caller utterances run through Stage 1 -> Stage 2 ASR ->
    cross-turn rolling context Stage 3 triage -> Stage 4 cognitive explainer.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from pipeline import ScamAnalyzerPipeline
from stage1_acoustic import SpeakerSegment, Stage1Output
from stage2_asr import ASRResult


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
    exceeds the turn-silence threshold (default 600 ms) or when the active
    utterance hits ``max_utterance_s`` (prevents unbounded memory growth).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        turn_silence_ms: int = 600,
        min_speech_ms: int = 400,
        energy_threshold: float = 0.02,
        max_utterance_s: float = 15.0,
    ):
        self.sample_rate = sample_rate
        self.frame_samples = max(1, sample_rate * frame_ms // 1000)
        self.turn_silence_frames = max(1, turn_silence_ms // frame_ms)
        self.min_speech_frames = max(1, min_speech_ms // frame_ms)
        self.energy_threshold = energy_threshold
        self.max_frames = max(self.min_speech_frames, int(max_utterance_s * 1000 // frame_ms))

        self._buffer: List[np.ndarray] = []
        self._remainder = np.zeros(0, dtype=np.float32)
        self._silent_frames = 0
        self._speech_frames = 0
        self._in_speech = False

    def feed_all(self, samples: np.ndarray) -> List[np.ndarray]:
        """Feed PCM samples and return 0..N completed utterances."""
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return []
        if self._remainder.size > 0:
            samples = np.concatenate([self._remainder, samples])

        utterances: List[np.ndarray] = []
        offset = 0
        while offset + self.frame_samples <= len(samples):
            frame = samples[offset : offset + self.frame_samples]
            offset += self.frame_samples
            energy = float(np.sqrt(np.mean(frame * frame)))
            is_speech = energy > self.energy_threshold

            if is_speech:
                self._buffer.append(frame.copy())
                self._speech_frames += 1
                self._silent_frames = 0
                self._in_speech = True
            else:
                self._silent_frames += 1
                if self._in_speech:
                    self._buffer.append(frame.copy())
                if self._in_speech and self._silent_frames >= self.turn_silence_frames:
                    if self._speech_frames >= self.min_speech_frames and self._buffer:
                        utterances.append(np.concatenate(self._buffer))
                    self._reset_turn()

            if self._in_speech and len(self._buffer) >= self.max_frames:
                if self._speech_frames >= self.min_speech_frames:
                    utterances.append(np.concatenate(self._buffer))
                self._reset_turn()

        self._remainder = samples[offset:].copy()
        return utterances

    def feed(self, samples: np.ndarray) -> Optional[np.ndarray]:
        """Convenience wrapper returning the first completed utterance, if any."""
        utterances = self.feed_all(samples)
        return utterances[0] if utterances else None

    def flush(self) -> Optional[np.ndarray]:
        """Return any buffered speech as a final utterance (call at stream end)."""
        if self._remainder.size > 0 and self._in_speech:
            self._buffer.append(self._remainder)
        self._remainder = np.zeros(0, dtype=np.float32)

        if self._buffer and self._speech_frames >= self.min_speech_frames:
            utterance = np.concatenate(self._buffer)
            self._reset_turn()
            return utterance
        self._reset_turn()
        return None

    def reset(self) -> None:
        self._remainder = np.zeros(0, dtype=np.float32)
        self._reset_turn()

    def _reset_turn(self) -> None:
        self._buffer = []
        self._silent_frames = 0
        self._speech_frames = 0
        self._in_speech = False


class StreamingScamAnalyzer:
    """
    Real-time streaming analyzer with cross-turn rolling call context.

    Can share a preloaded ``ScamAnalyzerPipeline`` across sessions while keeping
    turn detection, transcript history, and stats isolated per call.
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
        min_speech_ms: int = 400,
        max_utterance_s: float = 15.0,
        enable_deepfake: bool = True,
        demo_mode: bool = False,
        max_history_turns: int = 10,
        pipeline: Optional[ScamAnalyzerPipeline] = None,
    ):
        self.sample_rate = sample_rate
        self.turn_detector = TurnDetector(
            sample_rate=sample_rate,
            turn_silence_ms=turn_silence_ms,
            min_speech_ms=min_speech_ms,
            max_utterance_s=max_utterance_s,
        )
        self.alert_callback: Optional[Callable[[RealTimeAlert], None]] = None

        self._pipeline = pipeline or ScamAnalyzerPipeline(
            sample_rate=sample_rate,
            tau=tau,
            deepfake_checkpoint=deepfake_checkpoint,
            deepfake_device=deepfake_device,
            asr_model=asr_model,
            asr_auto_download=asr_auto_download,
            asr_model_dir=asr_model_dir,
            asr_force_stub=demo_mode,
            slm_backend=None,
            slm_model_path=None,
        )
        self._enable_deepfake = enable_deepfake
        self.demo_mode = demo_mode
        self.max_history_turns = max(1, max_history_turns)
        self._lock = threading.Lock()
        self._history_segments: List[SpeakerSegment] = []
        self._caller_deepfake_scores: List[float] = []
        self._turn_offset_s = 0.0
        self._stats = {
            "utterances": 0,
            "critical_alerts": 0,
            "caution_alerts": 0,
            "last_risk": 0.0,
        }

    def set_alert_callback(self, cb: Callable[[RealTimeAlert], None]) -> None:
        self.alert_callback = cb

    def reset_session(self) -> None:
        with self._lock:
            self.turn_detector.reset()
            self._history_segments.clear()
            self._caller_deepfake_scores.clear()
            self._turn_offset_s = 0.0
            self._stats = {
                "utterances": 0,
                "critical_alerts": 0,
                "caution_alerts": 0,
                "last_risk": 0.0,
            }

    def _emit(self, alert: RealTimeAlert) -> None:
        self._stats["utterances"] += 1
        if alert.kind == "critical":
            self._stats["critical_alerts"] += 1
        elif alert.kind == "caution":
            self._stats["caution_alerts"] += 1
        self._stats["last_risk"] = alert.risk_score / 100.0
        if self.alert_callback:
            self.alert_callback(alert)

    def feed_audio(
        self,
        samples: np.ndarray,
        timestamp_ms: Optional[float] = None,
    ) -> Optional[RealTimeAlert]:
        """Feed PCM chunk and return the latest alert generated, if any."""
        alerts = self.feed_audio_all(samples, timestamp_ms=timestamp_ms)
        return alerts[-1] if alerts else None

    def feed_audio_all(
        self,
        samples: np.ndarray,
        timestamp_ms: Optional[float] = None,
    ) -> List[RealTimeAlert]:
        """Feed PCM chunk and return all alerts produced by completed turns."""
        arr = np.asarray(samples, dtype=np.float32)
        if timestamp_ms is None:
            timestamp_ms = time.time() * 1000.0

        utterances = self.turn_detector.feed_all(arr)
        return [self._analyze_utterance(utt, timestamp_ms) for utt in utterances]

    def finish_stream(self) -> Optional[RealTimeAlert]:
        """Call when the audio stream ends to flush any remaining utterance."""
        utterance = self.turn_detector.flush()
        if utterance is None:
            return None
        return self._analyze_utterance(utterance, time.time() * 1000.0)

    def _analyze_utterance(
        self,
        utterance: np.ndarray,
        timestamp_ms: float,
    ) -> RealTimeAlert:
        with self._lock:
            turn_dur_s = len(utterance) / max(self.sample_rate, 1)
            # Run Stage 1 + Stage 2 on the new audio turn
            seg_bounds = self._pipeline.stage1.voice_activity_segments(utterance)
            if not seg_bounds:
                seg_bounds = [(0.0, round(turn_dur_s, 3))]
            turn_stage1 = self._pipeline.stage1.diarize(
                utterance, seg_bounds, run_deepfake=self._enable_deepfake
            )
            if not self._pipeline.asr.is_loaded and not self.demo_mode:
                self._pipeline.asr.load()
            turn_asr = self._pipeline.asr.transcribe(
                utterance,
                self.sample_rate,
                turn_stage1.segments,
                force_stub=True if self.demo_mode else None,
            )

            # Shift segment timestamps to call-relative elapsed timeline
            for seg in turn_stage1.segments:
                seg.start = round(seg.start + self._turn_offset_s, 3)
                seg.end = round(seg.end + self._turn_offset_s, 3)
            self._turn_offset_s = round(self._turn_offset_s + turn_dur_s + 0.6, 3)

            if self._enable_deepfake and turn_stage1.deepfake_spoof_score is not None:
                self._caller_deepfake_scores.append(turn_stage1.deepfake_spoof_score)

            # Append segments with speech into bounded cross-turn history
            for seg in turn_asr.segments:
                if seg.text and seg.text.strip():
                    self._history_segments.append(seg)
            max_segs = self.max_history_turns * 4
            if len(self._history_segments) > max_segs:
                self._history_segments = self._history_segments[-max_segs:]

            context_segments = self._history_segments or turn_asr.segments
            agg_df_score: Optional[float] = None
            agg_df_verdict: Optional[str] = None
            if self._enable_deepfake and self._caller_deepfake_scores:
                agg_df_score = round(
                    float(np.mean(self._caller_deepfake_scores[-self.max_history_turns :])),
                    4,
                )
                agg_df_verdict = (
                    "synthetic"
                    if agg_df_score >= self._pipeline.stage1.deepfake_threshold
                    else "human"
                )

            context_stage1 = Stage1Output(
                sample_rate=self.sample_rate,
                duration_seconds=self._turn_offset_s,
                segments=context_segments,
                caller_segments=[s for s in context_segments if s.speaker != "[USER]"],
                user_segments=[s for s in context_segments if s.speaker == "[USER]"],
                overall_urgency=turn_stage1.overall_urgency,
                deepfake_spoof_score=agg_df_score,
                deepfake_verdict=agg_df_verdict,
                vad_backend=turn_stage1.vad_backend,
            )
            context_asr = ASRResult(
                segments=context_segments,
                language=turn_asr.language,
                rtf=turn_asr.rtf,
                backend=turn_asr.backend,
            )

            triage = self._pipeline.triage.run(
                context_asr,
                context_stage1,
                deepfake_score=agg_df_score if self._enable_deepfake else None,
            )
            exp = self._pipeline.build_output(
                context_stage1, triage, run_deepfake=self._enable_deepfake
            )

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

        if triage.escalate and risk >= 70:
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
            explanation=None,
            deepfake={
                "verdict": exp.deepfake_verdict,
                "score": exp.deepfake_spoof_score,
            },
            timestamp_ms=timestamp_ms,
            raw_json=exp.model_dump_json(),
        )

        if triage.escalate:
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
