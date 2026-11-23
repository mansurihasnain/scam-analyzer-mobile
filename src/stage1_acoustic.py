"""
Stage 1 — Acoustic Gate: Voice Activity Detection, prosodic urgency extraction,
speaker diarization, and the integrated audio deepfake spoof score.

Implements architecture design notes §2 Stage 1A/1B plus the fraud-audio-detection
ResNet18+Bi-GRU deepfake detector as a parallel spoof-score vector
(cognitive design notes §5: plug voiceguard-style detection into Stage 1A).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from deepfake.inference import DeepfakeDetector
from utils import extract_prosody


@dataclass
class SpeakerSegment:
    start: float
    end: float
    speaker: str  # "[USER]", "[CALLER_1]", "[CALLER_2]", ...
    text: str = ""
    prosody: Optional[dict] = None
    deepfake_score: Optional[float] = None


@dataclass
class Stage1Output:
    sample_rate: int
    duration_seconds: float
    segments: List[SpeakerSegment] = field(default_factory=list)
    caller_segments: List[SpeakerSegment] = field(default_factory=list)
    user_segments: List[SpeakerSegment] = field(default_factory=list)
    overall_urgency: float = 0.0
    deepfake_spoof_score: Optional[float] = None
    deepfake_verdict: Optional[str] = None


class Stage1AcousticGate:
    def __init__(
        self,
        sample_rate: int = 16000,
        deepfake_detector: Optional[DeepfakeDetector] = None,
        owner_voiceprint_path: Optional[str] = None,
    ):
        self.sample_rate = sample_rate
        self.deepfake_detector = deepfake_detector
        self.owner_voiceprint_path = owner_voiceprint_path
        self._owner_embeddings: List[np.ndarray] = []

    # -- VAD (interface; Sherpa-ONNX Silero in production) ------------------

    def voice_activity_segments(
        self, waveform: np.ndarray
    ) -> List[Tuple[float, float]]:
        """
        Return list of (start_sec, end_sec) speech intervals.
        Production: Silero VAD v5 ONNX via sherpa-onnx (~1.8 MB).
        Here: energy-based fallback so the pipeline runs without ONNX weights.
        """
        frame = self.sample_rate // 100  # 10 ms
        energy = np.array(
            [
                np.sum(waveform[i : i + frame] ** 2)
                for i in range(0, len(waveform) - frame, frame)
            ],
            dtype=np.float64,
        )
        if energy.size == 0:
            return []
        energy = energy / (energy.max() + 1e-9)
        thr = 0.10
        active = energy > thr
        # Find contiguous active runs (in frame indices)
        runs: List[Tuple[int, int]] = []
        i = 0
        n = len(active)
        while i < n:
            if bool(active[i]):
                j = i
                while j < n and bool(active[j]):
                    j += 1
                runs.append((i, j))
                i = j
            else:
                i += 1
        # Merge runs separated by < 0.5 s silence (bridges modulation gaps)
        merge_gap_frames = int(0.5 * self.sample_rate / frame)
        merged_runs: List[Tuple[int, int]] = []
        for run in runs:
            if merged_runs and run[0] - merged_runs[-1][1] <= merge_gap_frames:
                merged_runs[-1] = (merged_runs[-1][0], run[1])
            else:
                merged_runs.append(run)
        # Convert to seconds and apply min-duration filter
        segments: List[Tuple[float, float]] = []
        min_frames = int(0.3 * self.sample_rate / frame)
        for a, b in merged_runs:
            if b - a >= min_frames:
                segments.append((a * frame / self.sample_rate, b * frame / self.sample_rate))
        return segments

    # -- Diarization (interface; pyannote + WeSpeaker in production) ---------

    def diarize(
        self,
        waveform: np.ndarray,
        segments: List[Tuple[float, float]],
        owner_embedding: Optional[np.ndarray] = None,
    ) -> List[SpeakerSegment]:
        """
        Assign [USER] vs [CALLER_N] labels per segment.
        Production: pyannote-segmentation-3.0 INT8 + WeSpeaker CAM++ x-vectors,
        cosine similarity vs enrolled owner voiceprint (>0.55 -> USER).
        Here: alternating labels fallback; first non-owner segment = CALLER_1.
        """
        speaker_segments: List[SpeakerSegment] = []
        caller_counter = 0
        last_speaker = None
        for start, end in segments:
            seg_wave = waveform[
                int(start * self.sample_rate) : int(end * self.sample_rate)
            ]
            prosody = extract_prosody(seg_wave, self.sample_rate)

            # Deepfake spoof score on first caller-ish segment only
            deepfake_score = None
            if (
                self.deepfake_detector is not None
                and self.deepfake_detector._loaded
                and len(seg_wave) >= int(0.5 * self.sample_rate)  # >= 0.5 s
            ):
                try:
                    prob, _, _ = self.deepfake_detector.predict(seg_wave, self.sample_rate)
                    deepfake_score = prob
                except Exception:
                    deepfake_score = None

            # Simple heuristics: tag first segment as USER if it matches owner
            # embedding (cosine > 0.55); otherwise alternate caller/user.
            speaker = last_speaker
            if last_speaker is None:
                if owner_embedding is not None and self._matches_owner(
                    seg_wave, owner_embedding
                ):
                    speaker = "[USER]"
                else:
                    speaker = "[CALLER_1]"
                    caller_counter = 1
            else:
                speaker = "[USER]" if last_speaker.startswith("[CALLER") else "[CALLER_1]"

            last_speaker = speaker
            seg = SpeakerSegment(
                start=start,
                end=end,
                speaker=speaker,
                prosody={
                    "speech_rate_wpm": prosody.speech_rate_wpm,
                    "f0_pitch_variance": prosody.f0_pitch_variance,
                    "urgency_score": prosody.urgency_score,
                },
                deepfake_score=deepfake_score,
            )
            speaker_segments.append(seg)

        # Aggregate deepfake score across caller segments
        caller_scores = [
            s.deepfake_score
            for s in speaker_segments
            if s.deepfake_score is not None and s.speaker != "[USER]"
        ]
        overall_deepfake = float(np.mean(caller_scores)) if caller_scores else None
        overall_deepfake_verdict = (
            "synthetic" if (overall_deepfake or 0) >= 0.5 else "human"
        )

        overall_urgency = float(
            np.mean([s.prosody["urgency_score"] for s in speaker_segments if s.prosody])
            if any(s.prosody for s in speaker_segments)
            else 0.0
        )

        return Stage1Output(
            sample_rate=self.sample_rate,
            duration_seconds=len(waveform) / self.sample_rate,
            segments=speaker_segments,
            caller_segments=[s for s in speaker_segments if s.speaker != "[USER]"],
            user_segments=[s for s in speaker_segments if s.speaker == "[USER]"],
            overall_urgency=round(overall_urgency, 3),
            deepfake_spoof_score=overall_deepfake,
            deepfake_verdict=overall_deepfake_verdict,
        )

    def _matches_owner(self, seg_wave: np.ndarray, owner_emb: np.ndarray) -> bool:
        # Placeholder: real impl extracts WeSpeaker CAM++ embedding & cosine sim
        return float(np.mean(np.abs(seg_wave))) < 0.01  # silence-ish -> owner-ish

    def build_transcript_placeholder(self, stage1: Stage1Output) -> str:
        """Build a speaker-tagged transcript placeholder for Stage 3/4.
        Production: Stage 2 ASR fills .text on each segment."""
        lines = []
        for seg in stage1.segments:
            tag = seg.speaker
            text = seg.text or "[transcript pending ASR]"
            lines.append(f"{tag}: {text}")
        return "\n".join(lines)
