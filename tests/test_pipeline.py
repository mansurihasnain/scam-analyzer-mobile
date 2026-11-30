"""Tests for the Scam Analyzer Mobile pipeline."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from asr_models import _find_extracted_model_dir, _safe_extract_tar
from config import load_config
from pipeline import ScamAnalyzerPipeline
from schema import AnalyzerOutput, GBNF_GRAMMAR
from stage1_acoustic import SpeakerSegment, Stage1Output
from stage2_asr import ASRResult, EdgeASR
from stage3_triage import Stage3TriageGate
from stage4_explainer import Stage4Explainer
from utils import _verhoeff_check, asymmetric_action_rule, extract_prosody, redact_pii


def _synthetic_scam_audio(duration_s: float = 5.0, sr: int = 16000) -> np.ndarray:
    """Synthesize voiced-ish audio so VAD detects speech."""
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    sig = 0.3 * np.sin(2 * np.pi * 120 * t) + 0.2 * np.sin(2 * np.pi * 300 * t)
    sig *= 1 + 0.5 * np.sin(2 * np.pi * 4 * t)
    return sig.astype(np.float32)


def _valid_aadhaar_12() -> str:
    """Find a deterministic 12-digit number passing Verhoeff checksum."""
    base = "49911866524"
    for d in "0123456789":
        cand = base + d
        if _verhoeff_check(cand):
            return f"{cand[:4]} {cand[4:8]} {cand[8:]}"
    raise RuntimeError("No valid Aadhaar digit found")


def test_load_config_and_env_override(monkeypatch):
    monkeypatch.setenv("SCAM_ANALYZER_TAU", "0.75")
    cfg = load_config()
    assert cfg.pipeline.sample_rate == 16000
    assert cfg.stage3.tau == pytest.approx(0.75)
    assert cfg.streaming.tau == pytest.approx(0.75)


def test_pipeline_runs_end_to_end():
    pipe = ScamAnalyzerPipeline(
        sample_rate=16000, tau=0.70, deepfake_enabled=False, asr_force_stub=True
    )
    audio = _synthetic_scam_audio()
    res = pipe.analyze_waveform(audio, 16000, run_deepfake=False)
    assert res.explanation is not None
    assert 0 <= res.explanation.overall_risk_score <= 100
    assert res.explanation.phase in ("fast_path", "deep_path")
    assert res.explanation.deepfake_verdict is None


def test_silence_returns_benign_without_fake_scam_text():
    pipe = ScamAnalyzerPipeline(
        sample_rate=16000, tau=0.70, deepfake_enabled=False, asr_force_stub=False
    )
    silence = np.zeros(16000 * 3, dtype=np.float32)
    res = pipe.analyze_waveform(silence, 16000, run_deepfake=False)
    assert res.stage1.segments == []
    assert res.escalated is False
    assert res.explanation.overall_risk_score == 0
    assert res.triage.risk_level == "Benign"


def test_redact_pii_comprehensive():
    aadhaar = _valid_aadhaar_12()
    text = (
        f"Aadhaar {aadhaar}, PAN ABCDE1234F, IFSC SBIN0001234, "
        "GSTIN 27AAPFU0939F1ZV, UPI fraudster@okicici, "
        "Email help@bank.com, Mobile +919876543210, Card 4532015112830366"
    )
    clean, matches = redact_pii(text)
    entities = {m.entity_type for m in matches}
    assert {"AADHAAR", "PAN", "IFSC", "GSTIN", "UPI_VPA", "EMAIL", "MOBILE", "BANK_ACCT"} <= entities
    assert aadhaar not in clean
    assert "ABCDE1234F" not in clean
    assert "SBIN0001234" not in clean
    assert "27AAPFU0939F1ZV" not in clean
    assert "fraudster@okicici" not in clean
    assert "help@bank.com" not in clean
    assert "9876543210" not in clean
    assert "4532015112830366" not in clean
    assert "<UPI_VPA_1>" in clean
    assert "<EMAIL_1>" in clean


def test_asymmetric_rule():
    level, score = asymmetric_action_rule(
        urgency=True,
        authority=True,
        secret_keeping=False,
        off_channel_migration=True,
        credential_or_money_request=False,
    )
    assert level == "Critical"
    assert score >= 0.9


def test_stage3_benign_vs_scam_and_deepfake_fusion():
    gate = Stage3TriageGate(tau=0.70)
    s1 = Stage1Output(sample_rate=16000, duration_seconds=5.0, overall_urgency=0.1)

    benign_seg = SpeakerSegment(0.0, 3.0, "[CALLER_1]", text="Hi mom, I reached safely and will call tonight.")
    benign_res = gate.run(ASRResult([benign_seg], "en"), s1)
    assert benign_res.escalate is False
    assert benign_res.overall_risk < 0.30

    # Regression: word boundaries ('fir' inside 'confirmed') & bank anti-fraud advisory
    confirmed_seg = SpeakerSegment(0.0, 3.0, "[CALLER_1]", text="Good morning, your dentist appointment is confirmed.")
    assert gate.run(ASRResult([confirmed_seg], "en"), s1).overall_risk < 0.30

    advisory_seg = SpeakerSegment(0.0, 3.0, "[CALLER_1]", text="Bank alert: did you attempt Rs 2500? We will never ask for OTP.")
    assert gate.run(ASRResult([advisory_seg], "en"), s1).overall_risk < 0.30

    scam_segs = [
        SpeakerSegment(0.0, 4.0, "[CALLER_1]", text="This is Inspector Sharma from CBI Cyber Crime. Your arrest warrant is issued."),
        SpeakerSegment(4.5, 9.0, "[CALLER_1]", text="Do not tell anyone and transfer money to the RBI supervision account within 15 minutes."),
    ]
    scam_s1 = Stage1Output(sample_rate=16000, duration_seconds=9.5, segments=scam_segs, caller_segments=scam_segs, overall_urgency=0.7)
    scam_res = gate.run(ASRResult(scam_segs, "en"), scam_s1)
    assert scam_res.escalate is True
    assert scam_res.risk_level == "Critical"
    assert len(scam_res.keyword_hits) >= 4

    # Deepfake + urgent money request should escalate even without CBI/police keywords
    clone_seg = SpeakerSegment(0.0, 4.0, "[CALLER_1]", text="Please send money right now, my account is blocked.")
    clone_s1 = Stage1Output(
        sample_rate=16000,
        duration_seconds=4.0,
        segments=[clone_seg],
        caller_segments=[clone_seg],
        overall_urgency=0.6,
        deepfake_spoof_score=0.92,
        deepfake_verdict="synthetic",
    )
    clone_res = gate.run(ASRResult([clone_seg], "en"), clone_s1)
    assert clone_res.escalate is True
    assert any(t["tactic"] == "AI Voice Clone / Deepfake" for t in clone_res.tactics_detected)


def test_stage4_uses_real_timestamps_and_valid_gbnf():
    seg1 = SpeakerSegment(5.0, 12.0, "[CALLER_1]", text="This is CBI Inspector Sharma issuing a digital arrest.")
    seg2 = SpeakerSegment(14.0, 22.0, "[CALLER_1]", text="Do not tell anyone and transfer to the safe account immediately.")
    s1 = Stage1Output(sample_rate=16000, duration_seconds=22.0, segments=[seg1, seg2], caller_segments=[seg1, seg2], overall_urgency=0.75)
    triage = Stage3TriageGate(tau=0.70).run(ASRResult([seg1, seg2], "en"), s1)
    exp = Stage4Explainer().explain(triage, s1)
    assert exp.phase == "deep_path"
    assert any(t.timestamp == "00:05 - 00:12" for t in exp.tactics_detected)
    assert any(t.timestamp == "00:14 - 00:22" for t in exp.tactics_detected)
    assert '"\\"overall_risk_score\\""' in GBNF_GRAMMAR
    assert "tactic-array" in GBNF_GRAMMAR
    assert "string-array" in GBNF_GRAMMAR


def test_edge_asr_joins_all_overlapping_whisper_segments():
    asr = EdgeASR(force_stub=False, allow_stub_fallback=False)
    fake_segs = [
        SimpleNamespace(start=0.2, end=1.5, text="This is Inspector"),
        SimpleNamespace(start=1.6, end=3.2, text="from Mumbai Cyber Crime."),
    ]
    asr._model = SimpleNamespace(
        transcribe=lambda audio, **kw: (iter(fake_segs), SimpleNamespace(language="en"))
    )
    asr._backend = "faster_whisper"
    asr._loaded = True

    sp = [SpeakerSegment(start=0.0, end=4.0, speaker="[CALLER_1]")]
    res = asr.transcribe(np.ones(16000 * 4, dtype=np.float32), 16000, sp)
    assert res.segments[0].text == "This is Inspector from Mumbai Cyber Crime."


def test_edge_asr_empty_output_stays_empty_in_prod_mode():
    asr = EdgeASR(force_stub=False, allow_stub_fallback=False)
    asr._model = SimpleNamespace(
        transcribe=lambda audio, **kw: (iter([]), SimpleNamespace(language="en"))
    )
    asr._backend = "faster_whisper"
    asr._loaded = True
    sp = [SpeakerSegment(start=0.0, end=2.0, speaker="[CALLER_1]")]
    res = asr.transcribe(np.ones(16000 * 2, dtype=np.float32), 16000, sp)
    assert res.segments[0].text == ""


def test_safe_extract_tar_and_find_model_dir(tmp_path: Path):
    pkg = tmp_path / "src_pkg"
    inner = pkg / "whisper-tiny.en"
    inner.mkdir(parents=True)
    (inner / "tiny.en-encoder.int8.onnx").write_bytes(b"enc")
    (inner / "tiny.en-decoder.int8.onnx").write_bytes(b"dec")
    (inner / "tokens.txt").write_text("a\n", encoding="utf-8")

    archive = tmp_path / "model.tar.bz2"
    with tarfile.open(archive, "w:bz2") as tf:
        tf.add(inner, arcname="whisper-tiny.en")

    dest = tmp_path / "out"
    dest.mkdir()
    _safe_extract_tar(archive, dest)
    found = _find_extracted_model_dir(dest)
    assert found is not None
    assert (found / "tokens.txt").exists()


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
    d = json.loads(out.model_dump_json())
    assert d["overall_risk_score"] == 85
