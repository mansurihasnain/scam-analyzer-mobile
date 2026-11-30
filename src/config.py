"""
Typed configuration loader for Scam Analyzer Mobile.

Reads ``config.yaml`` from the repository root (or ``SCAM_ANALYZER_CONFIG``)
and applies environment-variable overrides so CLI, Streamlit UI, and the
FastAPI WebSocket server share one source of truth.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]


def find_project_root() -> Path:
    """Resolve project root independently of OS, cwd, or install mode."""
    env_home = os.environ.get("SCAM_ANALYZER_HOME")
    if env_home:
        p = Path(env_home).expanduser().resolve()
        if p.exists():
            return p
    cwd = Path.cwd()
    if (cwd / "config.yaml").is_file() or (cwd / "models").is_dir():
        return cwd.resolve()
    return REPO_ROOT


class PipelineSettings(BaseModel):
    sample_rate: int = 16000
    tau: float = 0.70
    temperature: float = 2.0


class Stage1Settings(BaseModel):
    vad: str = "silero_v5"
    diarization: str = "pyannote_3_0_int8"
    deepfake_enabled: bool = True
    deepfake_model: str = "resnet18_bigru_attn"
    deepfake_checkpoint: Optional[str] = "models/best_model_real.pth"
    deepfake_device: str = "cpu"
    deepfake_threshold: Optional[float] = None
    deepfake_max_segments: int = 3


class Stage2Settings(BaseModel):
    asr_backend: str = "faster_whisper"
    asr_model: str = "tiny.en"
    asr_language: Optional[str] = "en"
    use_sherpa: bool = False
    download_asr_model: bool = True
    asr_model_dir: str = "models/asr"
    allow_stub_fallback: bool = False


class Stage3Settings(BaseModel):
    pii_redaction: bool = True
    use_neural_classifier: bool = False
    classifier_model_path: Optional[str] = None
    tau: float = 0.70
    temperature: float = 2.0


class Stage4Settings(BaseModel):
    slm_backend: Optional[str] = None
    slm_model_path: Optional[str] = None
    use_grammar: bool = True


class UISettings(BaseModel):
    demo_mode: bool = False
    theme: str = "light"


class IngestionSettings(BaseModel):
    android_adapters: List[str] = Field(
        default_factory=lambda: [
            "file_observer",
            "telecom_companion",
            "accessibility_loopback",
        ]
    )
    ios_adapters: List[str] = Field(
        default_factory=lambda: [
            "share_extension",
            "speakerphone_loopback",
            "callkit_voip",
        ]
    )


class StreamingSettings(BaseModel):
    sample_rate: int = 16000
    chunk_ms: int = 200
    turn_silence_ms: int = 600
    min_speech_ms: int = 400
    max_utterance_s: float = 15.0
    tau: float = 0.70
    ws_host: str = "0.0.0.0"
    ws_port: int = 8000
    enable_deepfake: bool = True
    demo_mode: bool = False
    max_history_turns: int = 10


class AppConfig(BaseModel):
    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)
    stage1: Stage1Settings = Field(default_factory=Stage1Settings)
    stage2: Stage2Settings = Field(default_factory=Stage2Settings)
    stage3: Stage3Settings = Field(default_factory=Stage3Settings)
    stage4: Stage4Settings = Field(default_factory=Stage4Settings)
    ui: UISettings = Field(default_factory=UISettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    streaming: StreamingSettings = Field(default_factory=StreamingSettings)

    def resolve_path(self, rel_or_abs: Optional[str]) -> Optional[str]:
        if not rel_or_abs:
            return None
        p = Path(rel_or_abs).expanduser()
        if p.is_absolute():
            return str(p)
        return str((find_project_root() / p).resolve())


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in ("1", "true", "yes", "on")


def load_config(config_path: Optional[str | Path] = None) -> AppConfig:
    """Load ``config.yaml`` if present and apply environment overrides."""
    candidates: List[Path] = []
    if config_path is not None:
        candidates.append(Path(config_path))
    env_path = os.environ.get("SCAM_ANALYZER_CONFIG")
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(Path.cwd() / "config.yaml")
    candidates.append(find_project_root() / "config.yaml")
    candidates.append(REPO_ROOT / "config.yaml")

    raw: dict = {}
    for cand in candidates:
        if cand.is_file():
            loaded = yaml.safe_load(cand.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw = loaded
            break

    cfg = AppConfig.model_validate(raw)

    # Environment overrides
    if "SCAM_ANALYZER_HOST" in os.environ:
        cfg.streaming.ws_host = os.environ["SCAM_ANALYZER_HOST"]
    if "SCAM_ANALYZER_PORT" in os.environ:
        cfg.streaming.ws_port = int(os.environ["SCAM_ANALYZER_PORT"])
    if "SCAM_ANALYZER_TAU" in os.environ:
        tau = float(os.environ["SCAM_ANALYZER_TAU"])
        cfg.pipeline.tau = tau
        cfg.stage3.tau = tau
        cfg.streaming.tau = tau
    if "SCAM_ANALYZER_ASR_MODEL" in os.environ:
        cfg.stage2.asr_model = os.environ["SCAM_ANALYZER_ASR_MODEL"]
    if "SCAM_ANALYZER_ASR_LANG" in os.environ:
        lang = os.environ["SCAM_ANALYZER_ASR_LANG"].strip()
        cfg.stage2.asr_language = None if lang.lower() in ("", "auto", "none") else lang
    if "SCAM_ANALYZER_DEEPFAKE_CHECKPOINT" in os.environ:
        cfg.stage1.deepfake_checkpoint = os.environ["SCAM_ANALYZER_DEEPFAKE_CHECKPOINT"]
    if "SCAM_ANALYZER_ASR_DIR" in os.environ:
        cfg.stage2.asr_model_dir = os.environ["SCAM_ANALYZER_ASR_DIR"]
    if "SCAM_ANALYZER_SLM_BACKEND" in os.environ:
        val = os.environ["SCAM_ANALYZER_SLM_BACKEND"].strip()
        cfg.stage4.slm_backend = None if val.lower() in ("", "none", "null") else val
    if "SCAM_ANALYZER_SLM_MODEL_PATH" in os.environ:
        cfg.stage4.slm_model_path = os.environ["SCAM_ANALYZER_SLM_MODEL_PATH"]
    if "SCAM_ANALYZER_DEMO_MODE" in os.environ:
        demo = _parse_bool(os.environ["SCAM_ANALYZER_DEMO_MODE"])
        cfg.streaming.demo_mode = demo
        cfg.ui.demo_mode = demo

    return cfg
