"""
Four-Stage Cascading Gated Funnel pipeline + Cognitive Social-Engineering Analyzer,
with the integrated audio deepfake detector (ResNet18 + Bi-GRU) wired into Stage 1A.

Stages:
  1. Acoustic Gate (VAD + prosody + diarization + deepfake spoof score)
  2. Edge ASR (sherpa-onnx / faster-whisper)
  3. PII excision + semantic triage (tau >= 0.70 escalates)
  4. Cognitive SLM explanation (grammar-constrained JSON / template fallback)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from config import AppConfig, find_project_root, load_config
from deepfake.inference import DeepfakeDetector
from schema import AnalyzerOutput, DetectedTactic
from stage1_acoustic import Stage1AcousticGate, Stage1Output
from stage2_asr import ASRResult, EdgeASR
from stage3_triage import Stage3TriageGate, TriageResult
from stage4_explainer import (
    TACTIC_KEY_TO_INFO,
    Stage4Explainer,
    find_quote_and_timestamp,
)

DISPLAY_TO_KEY = {info[0]: key for key, info in TACTIC_KEY_TO_INFO.items()}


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
        temperature: float = 2.0,
        deepfake_checkpoint: Optional[str] = None,
        deepfake_device: str = "cpu",
        deepfake_enabled: bool = True,
        deepfake_threshold: Optional[float] = None,
        deepfake_max_segments: int = 3,
        vad_backend: str = "energy",
        asr_model: str = "tiny.en",
        asr_language: Optional[str] = None,
        use_sherpa: bool = False,
        asr_auto_download: bool = True,
        asr_model_dir: str = "models/asr",
        asr_force_stub: bool = False,
        asr_allow_stub_fallback: bool = False,
        pii_redaction: bool = True,
        use_neural_classifier: bool = False,
        classifier_model_path: Optional[str] = None,
        slm_backend: Optional[str] = None,
        slm_model_path: Optional[str] = None,
        use_grammar: bool = True,
        *,
        shared_deepfake: Optional[DeepfakeDetector] = None,
        shared_asr: Optional[EdgeASR] = None,
    ):
        self.sample_rate = sample_rate
        self.deepfake: Optional[DeepfakeDetector] = shared_deepfake

        if self.deepfake is None and deepfake_enabled:
            models_dir = Path(
                os.environ.get("SCAM_ANALYZER_MODELS_DIR")
                or (find_project_root() / "models")
            )
            default_ckpt = models_dir / "best_model_real.pth"
            if not default_ckpt.exists():
                default_ckpt = models_dir / "best_model10.pth"
            if deepfake_checkpoint is None and default_ckpt.exists():
                deepfake_checkpoint = str(default_ckpt)
            if deepfake_checkpoint:
                self.deepfake = DeepfakeDetector(
                    checkpoint_path=deepfake_checkpoint,
                    device=deepfake_device,
                    threshold=deepfake_threshold,
                )

        self.stage1 = Stage1AcousticGate(
            sample_rate=sample_rate,
            deepfake_detector=self.deepfake,
            vad_backend=vad_backend,
            deepfake_threshold=(
                self.deepfake.threshold
                if deepfake_threshold is None and self.deepfake is not None
                else (deepfake_threshold if deepfake_threshold is not None else 0.50)
            ),
            deepfake_max_segments=deepfake_max_segments,
        )

        self.asr = shared_asr or EdgeASR(
            model_name=asr_model,
            language=asr_language,
            use_sherpa=use_sherpa,
            auto_download=asr_auto_download,
            asr_model_dir=asr_model_dir,
            force_stub=asr_force_stub,
            allow_stub_fallback=asr_allow_stub_fallback,
        )
        self.triage = Stage3TriageGate(
            tau=tau,
            temperature=temperature,
            pii_redaction=pii_redaction,
            use_neural_classifier=use_neural_classifier,
            classifier_model_path=classifier_model_path,
        )
        self.explainer = Stage4Explainer(
            slm_backend=slm_backend,
            model_path=slm_model_path,
            use_grammar=use_grammar,
        )

    @classmethod
    def from_config(
        cls,
        cfg: Optional[AppConfig] = None,
        *,
        asr_force_stub: Optional[bool] = None,
        shared_deepfake: Optional[DeepfakeDetector] = None,
        shared_asr: Optional[EdgeASR] = None,
    ) -> "ScamAnalyzerPipeline":
        cfg = cfg or load_config()
        ckpt = cfg.resolve_path(cfg.stage1.deepfake_checkpoint)
        if ckpt and not Path(ckpt).exists():
            ckpt = None
        return cls(
            sample_rate=cfg.pipeline.sample_rate,
            tau=cfg.stage3.tau,
            temperature=cfg.stage3.temperature,
            deepfake_checkpoint=ckpt,
            deepfake_device=cfg.stage1.deepfake_device,
            deepfake_enabled=cfg.stage1.deepfake_enabled,
            deepfake_threshold=cfg.stage1.deepfake_threshold,
            deepfake_max_segments=cfg.stage1.deepfake_max_segments,
            vad_backend=cfg.stage1.vad,
            asr_model=cfg.stage2.asr_model,
            asr_language=cfg.stage2.asr_language,
            use_sherpa=cfg.stage2.use_sherpa,
            asr_auto_download=cfg.stage2.download_asr_model,
            asr_model_dir=cfg.resolve_path(cfg.stage2.asr_model_dir) or "models/asr",
            asr_force_stub=(
                asr_force_stub if asr_force_stub is not None else cfg.ui.demo_mode
            ),
            asr_allow_stub_fallback=cfg.stage2.allow_stub_fallback,
            pii_redaction=cfg.stage3.pii_redaction,
            use_neural_classifier=cfg.stage3.use_neural_classifier,
            classifier_model_path=cfg.resolve_path(cfg.stage3.classifier_model_path),
            slm_backend=cfg.stage4.slm_backend,
            slm_model_path=cfg.resolve_path(cfg.stage4.slm_model_path),
            use_grammar=cfg.stage4.use_grammar,
            shared_deepfake=shared_deepfake,
            shared_asr=shared_asr,
        )

    def build_output(
        self,
        stage1: Stage1Output,
        triage: TriageResult,
        run_deepfake: bool = True,
    ) -> AnalyzerOutput:
        """Run Stage 4 (deep path) or fast-path output construction from Stage 1+3."""
        deepfake_score = stage1.deepfake_spoof_score if run_deepfake else None
        deepfake_verdict = stage1.deepfake_verdict if run_deepfake else None

        if triage.escalate:
            return self.explainer.explain(
                triage,
                stage1,
                deepfake_score=deepfake_score,
                deepfake_verdict=deepfake_verdict,
            )

        # Fast path: bind each detected tactic to its real quote & timestamp
        lines = [ln for ln in triage.sanitized_transcript.split("\n") if ln.strip()]
        used_quotes: set[str] = set()
        fast_tactics = []
        for t in triage.tactics_detected:
            display = t["tactic"]
            key = DISPLAY_TO_KEY.get(display)
            keywords = TACTIC_KEY_TO_INFO[key][1] if key else []
            quote, ts = find_quote_and_timestamp(
                stage1.segments, lines, keywords, used_quotes
            )
            used_quotes.add(quote)
            fast_tactics.append(
                DetectedTactic(
                    tactic=display,
                    confidence=t["confidence"],
                    timestamp=ts,
                    exact_quote=quote,
                    psychological_explanation=self.explainer._explain_tactic(display, quote),
                )
            )

        verdict_suffix = (
            ", ".join(t.tactic for t in fast_tactics)
            if fast_tactics
            else triage.asymmetry[0]
        )
        return AnalyzerOutput(
            overall_risk_score=int(round(triage.overall_risk * 100)),
            threat_verdict=f"{triage.risk_level}: {verdict_suffix}",
            deepfake_spoof_score=deepfake_score,
            deepfake_verdict=deepfake_verdict,
            tactics_detected=fast_tactics,
            escalation_threshold_crossed=False,
            phase="fast_path",
        )

    def analyze_waveform(
        self,
        waveform,
        sample_rate: int,
        run_deepfake: bool = True,
        force_stub: Optional[bool] = None,
    ) -> PipelineResult:
        if isinstance(waveform, list):
            waveform = np.array(waveform, dtype=np.float32)
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if sample_rate != self.sample_rate and waveform.size > 0:
            import librosa

            waveform = librosa.resample(
                waveform, orig_sr=sample_rate, target_sr=self.sample_rate
            ).astype(np.float32)

        # Stage 1: Acoustic gate (+ deepfake spoof score on caller segments)
        segments = self.stage1.voice_activity_segments(waveform)
        stage1 = self.stage1.diarize(waveform, segments, run_deepfake=run_deepfake)

        # Stage 2: Edge ASR (lazy-loaded once)
        if not self.asr.is_loaded:
            self.asr.load()
        asr = self.asr.transcribe(
            waveform, self.sample_rate, stage1.segments, force_stub=force_stub
        )

        # Stage 3: PII excision + semantic triage
        triage = self.triage.run(
            asr,
            stage1,
            deepfake_score=(stage1.deepfake_spoof_score if run_deepfake else None),
        )

        # Stage 4 / fast path
        explanation = self.build_output(stage1, triage, run_deepfake=run_deepfake)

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
        force_stub: Optional[bool] = None,
    ) -> PipelineResult:
        waveform, sr = self._load_audio_file(audio_file)
        return self.analyze_waveform(
            waveform, sr, run_deepfake=run_deepfake, force_stub=force_stub
        )

    @staticmethod
    def _load_audio_file(audio_file: str):
        """
        Load an audio file into a mono float32 numpy array at its native sample rate.

        Tries soundfile first (wav, flac, ogg, opus, ...). Falls back to ffmpeg
        for mp4, m4a, aac, webm, and video containers.
        """
        path = Path(audio_file)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_file}")

        try:
            waveform, sr = sf.read(audio_file, dtype="float32")
            if waveform.ndim > 1:
                waveform = waveform.mean(axis=1)
            return waveform.astype(np.float32), int(sr)
        except Exception as sf_err:
            ffmpeg_bin = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg")
            if not ffmpeg_bin:
                try:
                    import imageio_ffmpeg  # type: ignore

                    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
                except Exception:
                    ffmpeg_bin = None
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
