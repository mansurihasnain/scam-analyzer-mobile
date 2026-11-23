"""
Four-Stage Cascading Gated Funnel pipeline (architecture design notes) + Cognitive
Social-Engineering Analyzer (cognitive design notes), with the integrated audio
deepfake detector (mlvanguards/fraud-audio-detection) wired into Stage 1A.

Stages:
  1. Acoustic Gate (VAD + prosody + diarization + deepfake spoof score)
  2. Edge ASR (sherpa-onnx / faster-whisper)
  3. PII excision + semantic triage (tau >= 0.70 escalates)
  4. Cognitive SLM explanation (grammar-constrained JSON)

Two-phase memory: Stage 4 runs only when Stage 3 escalates (fast_path vs deep_path).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from deepfake.inference import DeepfakeDetector
from schema import AnalyzerOutput, DetectedTactic
from stage1_acoustic import Stage1AcousticGate, Stage1Output
from stage2_asr import EdgeASR, ASRResult
from stage3_triage import Stage3TriageGate, TriageResult
from stage4_explainer import Stage4Explainer


@dataclass
class PipelineResult:
    stage1: Stage1Output
    asr: ASRResult
    triage: TriageResult
    explanation: Optional[AnalyzerOutput]
    escalated: bool


class ScamAnalyzerPipeline:
    def __init__(
        self,
        sample_rate: int = 16000,
        tau: float = 0.70,
        deepfake_checkpoint: Optional[str] = None,
        deepfake_device: str = "cpu",
        asr_model: str = "tiny.en",
        asr_language: Optional[str] = None,
        asr_auto_download: bool = True,
        asr_model_dir: str = "models/asr",
        asr_force_stub: bool = False,
        slm_backend: Optional[str] = None,
        slm_model_path: Optional[str] = None,
    ):
        self.sample_rate = sample_rate
        self.stage1 = Stage1AcousticGate(sample_rate=sample_rate)
        self.deepfake: Optional[DeepfakeDetector] = None
        # Auto-discover a trained checkpoint so Stage 1A works with real weights.
        models_dir = Path(__file__).resolve().parents[1] / "models"
        default_ckpt = models_dir / "best_model_real.pth"
        if not default_ckpt.exists():
            default_ckpt = models_dir / "best_model10.pth"
        if deepfake_checkpoint is None and default_ckpt.exists():
            deepfake_checkpoint = str(default_ckpt)
        if deepfake_checkpoint:
            self.deepfake = DeepfakeDetector(
                checkpoint_path=deepfake_checkpoint, device=deepfake_device
            )
        self.stage1.deepfake_detector = self.deepfake
        self.asr = EdgeASR(
            model_name=asr_model,
            language=asr_language,
            auto_download=asr_auto_download,
            asr_model_dir=asr_model_dir,
            force_stub=asr_force_stub,
        )
        self.triage = Stage3TriageGate(tau=tau)
        self.explainer = Stage4Explainer(
            slm_backend=slm_backend, model_path=slm_model_path
        )

    def analyze_waveform(
        self,
        waveform,
        sample_rate: int,
        run_deepfake: bool = True,
    ) -> PipelineResult:
        import numpy as np

        if isinstance(waveform, list):
            waveform = np.array(waveform, dtype=np.float32)
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if sample_rate != self.sample_rate:
            import librosa

            waveform = librosa.resample(
                waveform, orig_sr=sample_rate, target_sr=self.sample_rate
            ).astype(np.float32)

        # Stage 1: Acoustic gate (+ deepfake spoof score on caller segments)
        segments = self.stage1.voice_activity_segments(waveform)
        stage1 = self.stage1.diarize(waveform, segments)

        # Stage 2: Edge ASR
        self.asr.load()
        asr = self.asr.transcribe(waveform, self.sample_rate, stage1.segments)

        # Stage 3: PII excision + semantic triage
        triage = self.triage.run(asr, stage1)

        # Stage 4: Cognitive explanation (only on escalation / deep_path)
        explanation = None
        if triage.escalate:
            deepfake_score = stage1.deepfake_spoof_score if run_deepfake else None
            deepfake_verdict = stage1.deepfake_verdict if run_deepfake else None
            explanation = self.explainer.explain(
                triage, stage1,
                deepfake_score=deepfake_score,
                deepfake_verdict=deepfake_verdict,
            )
        else:
            # Fast path: keep the Stage 1A deepfake verdict too, otherwise a
            # cloned voice on a medium-risk turn is reported with no spoof score.
            explanation = AnalyzerOutput(
                overall_risk_score=int(round(triage.overall_risk * 100)),
                threat_verdict=f"{triage.risk_level}: {triage.asymmetry[0]}",
                deepfake_spoof_score=(
                    stage1.deepfake_spoof_score if run_deepfake else None
                ),
                deepfake_verdict=(
                    stage1.deepfake_verdict if run_deepfake else None
                ),
                tactics_detected=[
                    DetectedTactic(
                        tactic=t["tactic"],
                        confidence=t["confidence"],
                        timestamp="00:00 - 00:30",
                        exact_quote="",
                        psychological_explanation="Fast-path triage flagged this tactic.",
                    )
                    for t in triage.tactics_detected
                ],
                escalation_threshold_crossed=False,
                phase="fast_path",
            )

        return PipelineResult(
            stage1=stage1,
            asr=asr,
            triage=triage,
            explanation=explanation,
            escalated=triage.escalate,
        )

    def analyze_file(
        self,
        audio_file: str,
        run_deepfake: bool = True,
    ) -> PipelineResult:
        import numpy as np

        waveform, sr = self._load_audio_file(audio_file)
        return self.analyze_waveform(waveform, sr, run_deepfake=run_deepfake)

    @staticmethod
    def _load_audio_file(audio_file: str):
        """
        Load an audio file into a mono float32 numpy array at its native sample rate.

        Tries soundfile first (wav, flac, ogg, opus, ...). If soundfile cannot
        read the file (mp4, m4a, aac, webm, video containers, ...), it converts
        to a temporary 16 kHz mono WAV with ffmpeg and loads that instead.
        """
        import subprocess
        import tempfile
        from pathlib import Path

        import numpy as np
        import soundfile as sf

        path = Path(audio_file)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_file}")

        # --- Try soundfile directly (wav, flac, ogg, etc.) ---
        try:
            waveform, sr = sf.read(audio_file, dtype="float32")
            if waveform.ndim > 1:
                waveform = waveform.mean(axis=1)
            return waveform.astype(np.float32), int(sr)
        except Exception as sf_err:
            # soundfile failed — transcode with ffmpeg (mp4/m4a/aac/webm/video).
            import os
            import shutil

            ffmpeg_bin = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg")
            if not ffmpeg_bin:
                raise RuntimeError(
                    f"Could not load audio file '{audio_file}'.\n"
                    f"  soundfile error: {sf_err}\n"
                    "  ffmpeg was not found on PATH. Install ffmpeg "
                    "(https://ffmpeg.org) or set FFMPEG_BIN and retry."
                ) from sf_err
            with tempfile.TemporaryDirectory(prefix="scam_analyzer_audio_") as tmp_dir:
                tmp_wav = Path(tmp_dir) / "converted.wav"
                try:
                    subprocess.run(
                        [
                            ffmpeg_bin, "-y", "-v", "error", "-i", str(path),
                            "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                            str(tmp_wav),
                        ],
                        check=True,
                        capture_output=True,
                    )
                    waveform, sr = sf.read(str(tmp_wav), dtype="float32")
                    if waveform.ndim > 1:
                        waveform = waveform.mean(axis=1)
                    return waveform.astype(np.float32), int(sr)
                except Exception as ff_err:
                    raise RuntimeError(
                        f"Could not load audio file '{audio_file}'.\n"
                        f"  soundfile error: {sf_err}\n"
                        f"  ffmpeg error: {ff_err}\n"
                        "Convert the file to .wav manually and retry."
                    ) from ff_err
