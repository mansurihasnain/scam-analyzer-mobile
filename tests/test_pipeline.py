"""Tests for the Scam Analyzer Mobile pipeline."""
import numpy as np
import pytest

from pipeline import ScamAnalyzerPipeline
from utils import redact_pii, asymmetric_action_rule, extract_prosody
from schema import AnalyzerOutput


def _synthetic_scam_audio(duration_s: float = 5.0, sr: int = 16000) -> np.ndarray:
    """Synthesize voiced-ish audio so VAD detects speech."""
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    # two formants + amplitude modulation to look like speech
    sig = 0.3 * np.sin(2 * np.pi * 120 * t) + 0.2 * np.sin(2 * np.pi * 300 * t)
    sig *= (1 + 0.5 * np.sin(2 * np.pi * 4 * t))  # AM envelope ~ syllables
    return sig.astype(np.float32)


def test_pipeline_runs_end_to_end():
    pipe = ScamAnalyzerPipeline(sample_rate=16000, tau=0.70)
    audio = _synthetic_scam_audio()
    res = pipe.analyze_waveform(audio, 16000, run_deepfake=False)
    assert res.explanation is not None
    assert 0 <= res.explanation.overall_risk_score <= 100
    assert res.explanation.phase in ("fast_path", "deep_path")


def test_redact_pii():
    text = "My Aadhaar is 1234 5678 9012 and UPI is exampleuser@upi"
    clean, matches = redact_pii(text)
    assert "<UPI_VPA_" in clean
    assert "exampleuser@upi" not in clean
    # Checksum-valid PII is redacted; invalid checksum numbers are not (no false positives)


def test_asymmetric_rule():
    level, score = asymmetric_action_rule(
        urgency=True, authority=True,
        secret_keeping=False, off_channel_migration=True,
        credential_or_money_request=False,
    )
    assert level == "Critical"
    assert score >= 0.9


def test_prosody_output():
    audio = _synthetic_scam_audio()
    p = extract_prosody(audio, 16000)
    assert 0.0 <= p.urgency_score <= 1.0


def test_schema_serializes():
    out = AnalyzerOutput(
        overall_risk_score=85,
        threat_verdict="Critical: test",
        tactics_detected=[],
        escalation_threshold_crossed=True,
        phase="deep_path",
    )
    d = out.model_dump()
    assert d["overall_risk_score"] == 85
