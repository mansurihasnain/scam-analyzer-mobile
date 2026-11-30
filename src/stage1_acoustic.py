"""
Stage 1 — Acoustic Gate: Voice Activity Detection, prosodic urgency extraction,
speaker diarization, and the integrated audio deepfake spoof score.

Implements architecture design notes §2 Stage 1A/1B plus the fraud-audio-detection
ResNet18+Bi-GRU deepfake detector as a parallel spoof-score vector.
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
    vad_backend: str = "energy"


class Stage1AcousticGate:
    def __init__(
        self,
        sample_rate: int = 16000,
        deepfake_detector: Optional[DeepfakeDetector] = None,
        owner_voiceprint_path: Optional[str] = None,
        vad_backend: str = "energy",
        deepfake_threshold: float = 0.50,
        deepfake_max_segments: int = 3,
    ):
        self.sample_rate = sample_rate
        self.deepfake_detector = deepfake_detector
        self.owner_voiceprint_path = owner_voiceprint_path
        self.vad_backend = vad_backend
        self.deepfake_threshold = deepfake_threshold
        self.deepfake_max_segments = max(1, deepfake_max_segments)
        self._owner_embeddings: List[np.ndarray] = []
        self._silero_model = None
        self._silero_get_ts = None
        self._active_vad_backend = "energy"

    # -- VAD -----------------------------------------------------------------

    def _try_silero_vad(self, waveform: np.ndarray) -> Optional[List[Tuple[float, float]]]:
        """Try local Silero VAD (without triggering unexpected network downloads)."""
        if self.vad_backend == "energy":
            return None
        try:
            if self._silero_model is None:
                from silero_vad import get_speech_timestamps, load_silero_vad  # type: ignore

                self._silero_model = load_silero_vad()
                self._silero_get_ts = get_speech_timestamps
                self._active_vad_backend = "silero_v5"
            import torch

            audio_t = torch.from_numpy(np.asarray(waveform, dtype=np.float32))
            ts = self._silero_get_ts(
                audio_t,
                self._silero_model,
                sampling_rate=self.sample_rate,
                min_speech_duration_ms=300,
                min_silence_duration_ms=500,
                return_seconds=True,
            )
            return [(float(item["start"]), float(item["end"])) for item in ts]
        except Exception:
            return None

    def voice_activity_segments(
        self, waveform: np.ndarray
    ) -> List[Tuple[float, float]]:
        """
        Return list of (start_sec, end_sec) speech intervals.
        Uses Silero VAD v5 when installed, falling back to an energy-gated VAD
        with an absolute noise-floor guard so silence never triggers false turns.
        """
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if waveform.size == 0:
            return []

        # Absolute silence / very low noise floor guard
        peak = float(np.max(np.abs(waveform)))
        rms = float(np.sqrt(np.mean(waveform * waveform)))
        if peak < 1e-3 or rms < 5e-4:
            return []

        if self.vad_backend in ("silero_v5", "auto"):
            silero_segs = self._try_silero_vad(waveform)
            if silero_segs is not None:
                return silero_segs

        self._active_vad_backend = "energy"
        frame = max(1, self.sample_rate // 100)  # 10 ms
        n_frames = (len(waveform) - frame) // frame
        if n_frames <= 0:
            return []

        frames = waveform[: n_frames * frame].reshape(n_frames, frame)
        energy = np.sum(frames * frames, axis=1).astype(np.float64)
        max_e = float(energy.max())
        if max_e <= 1e-9:
            return []
        energy = energy / max_e
        thr = 0.10
        active = energy > thr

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

        segments: List[Tuple[float, float]] = []
        min_frames = int(0.3 * self.sample_rate / frame)
        for a, b in merged_runs:
            if b - a >= min_frames:
                segments.append(
                    (round(a * frame / self.sample_rate, 3), round(b * frame / self.sample_rate, 3))
                )
        return segments

    # -- Diarization & Stage 1A Deepfake Scoring -----------------------------

    def diarize(
        self,
        waveform: np.ndarray,
        segments: List[Tuple[float, float]],
        owner_embedding: Optional[np.ndarray] = None,
        run_deepfake: bool = True,
    ) -> Stage1Output:
        """
        Assign [USER] vs [CALLER_N] labels per segment and run Stage 1A
        deepfake spoof scoring on isolated caller segments.
        """
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        speaker_segments: List[SpeakerSegment] = []
        last_speaker: Optional[str] = None
        scored_caller_count = 0

        for start, end in segments:
            s_idx = max(0, int(start * self.sample_rate))
            e_idx = min(len(waveform), int(end * self.sample_rate))
            seg_wave = waveform[s_idx:e_idx]
            if seg_wave.size == 0:
                continue

            prosody = extract_prosody(seg_wave, self.sample_rate)

            if last_speaker is None:
                if owner_embedding is not None and self._matches_owner(seg_wave, owner_embedding):
                    speaker = "[USER]"
                else:
                    speaker = "[CALLER_1]"
            else:
                speaker = "[USER]" if last_speaker.startswith("[CALLER") else "[CALLER_1]"
            last_speaker = speaker

            deepfake_score: Optional[float] = None
            if (
                run_deepfake
                and speaker != "[USER]"
                and scored_caller_count < self.deepfake_max_segments
                and self.deepfake_detector is not None
                and self.deepfake_detector._loaded
                and len(seg_wave) >= int(0.5 * self.sample_rate)
            ):
                try:
                    prob, _, _ = self.deepfake_detector.predict(seg_wave, self.sample_rate)
                    deepfake_score = round(float(prob), 4)
                    scored_caller_count += 1
                except Exception:
                    deepfake_score = None

            seg = SpeakerSegment(
                start=float(start),
                end=float(end),
                speaker=speaker,
                prosody={
                    "speech_rate_wpm": prosody.speech_rate_wpm,
                    "f0_pitch_variance": prosody.f0_pitch_variance,
                    "urgency_score": prosody.urgency_score,
                },
                deepfake_score=deepfake_score,
            )
            speaker_segments.append(seg)

        # Duration-weighted deepfake score across scored caller segments
        caller_weighted = [
            (s.deepfake_score, max(s.end - s.start, 0.1))
            for s in speaker_segments
            if s.deepfake_score is not None and s.speaker != "[USER]"
        ]
        if caller_weighted:
            total_w = sum(w for _, w in caller_weighted)
            overall_deepfake = round(
                sum(score * w for score, w in caller_weighted) / max(total_w, 1e-6), 4
            )
            overall_deepfake_verdict: Optional[str] = (
                "synthetic" if overall_deepfake >= self.deepfake_threshold else "human"
            )
        else:
            overall_deepfake = None
            overall_deepfake_verdict = None

        overall_urgency = float(
            np.mean([s.prosody["urgency_score"] for s in speaker_segments if s.prosody])
            if any(s.prosody for s in speaker_segments)
            else 0.0
        )

        return Stage1Output(
            sample_rate=self.sample_rate,
            duration_seconds=round(len(waveform) / max(self.sample_rate, 1), 3),
            segments=speaker_segments,
            caller_segments=[s for s in speaker_segments if s.speaker != "[USER]"],
            user_segments=[s for s in speaker_segments if s.speaker == "[USER]"],
            overall_urgency=round(overall_urgency, 3),
            deepfake_spoof_score=overall_deepfake,
            deepfake_verdict=overall_deepfake_verdict,
            vad_backend=self._active_vad_backend,
        )

    def _matches_owner(self, seg_wave: np.ndarray, owner_emb: np.ndarray) -> bool:
        return float(np.mean(np.abs(seg_wave))) < 0.01

    def build_transcript_placeholder(self, stage1: Stage1Output) -> str:
        """Build a speaker-tagged transcript placeholder for Stage 3/4."""
        lines = []
        for seg in stage1.segments:
            tag = seg.speaker
            text = seg.text or "[transcript pending ASR]"
            lines.append(f"{tag}: {text}")
        return "\n".join(lines)
