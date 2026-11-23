"""
Streamlit demo UI for the Scam Analyzer Mobile pipeline.

Run:  streamlit run ui/streamlit_app.py
      (from the repository root)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st

# Allow running both as `streamlit run ui/streamlit_app.py` and as a module
import sys
from pathlib import Path as _P

ROOT = _P(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pipeline import ScamAnalyzerPipeline  # noqa: E402


st.set_page_config(
    page_title="Scam Analyzer Mobile",
    page_icon="🛡️",
    layout="centered",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem;}
    .verdict-box {
        border-radius: 12px; padding: 1.25rem; margin-top: 1rem;
        background: #ffffff; box-shadow: 0 2px 10px rgba(0,0,0,0.08);
        border-left: 6px solid;
    }
    .v-critical {border-color: #dc2626; background: #fef2f2;}
    .v-high     {border-color: #ea580c; background: #fff7ed;}
    .v-medium   {border-color: #d97706; background: #fdfbf7;}
    .v-low      {border-color: #15803d; background: #f0fdf4;}
    .tactic-card {
        border-radius: 8px; padding: 0.75rem; margin: 0.5rem 0;
        background: #f8fafc; border: 1px solid #e2e8f0;
    }
    .small {font-size: 0.85rem; color: #64748b;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛡️ Scam Analyzer Mobile")
st.caption(
    "Low-compute, on-device social-engineering detection — audio deepfake "
    "scoring + cognitive psychological explanation. "
    "Four-stage gated funnel (VAD → Edge ASR → PII/Triage → SLM explainer)."
)

with st.sidebar:
    st.header("Configuration")
    uploaded = st.file_uploader(
        "Upload call recording (wav / flac / mp3 / mp4 / m4a / aac / ogg)",
        type=["wav", "flac", "mp3", "mp4", "m4a", "aac", "ogg", "opus", "webm"],
        help="MP4/M4A/AAC are decoded with ffmpeg. Install ffmpeg if conversion fails.",
    )
    run_deepfake = st.checkbox("Run audio deepfake detector (Stage 1A)", value=True)
    use_demo_transcript = st.checkbox(
        "Demo mode: use scripted scam transcript (no ASR)", value=False,
        help="Skips the ASR model and injects the built-in digital-arrest scam "
             "utterances so the critical path is guaranteed to fire.",
    )
    asr_model = st.selectbox(
        "ASR model", ["tiny.en", "tiny", "base", "small"], index=0,
        help="Use 'tiny' or larger for Hindi/Gujarati; 'tiny.en' is English-only.",
    )
    asr_lang = st.selectbox("ASR language", ["Auto", "en", "hi", "gu"], index=0)
    st.divider()
    st.subheader("Pipeline stages")
    st.write("1. Acoustic Gate (VAD + prosody + diarization)")
    st.write("2. Edge ASR (faster-whisper demo stub)")
    st.write("3. PII excision + semantic triage (τ = 0.70)")
    st.write("4. Cognitive SLM explanation (grammar-constrained JSON)")
    st.divider()
    st.markdown(
        "Integrated deepfake model architecture from "
        "[mlvanguards/fraud-audio-detection](https://github.com/mlvanguards/fraud-audio-detection) "
        "(ResNet18 + Bi-GRU)."
    )


def verdict_class(score: int) -> str:
    if score >= 80:
        return "v-critical"
    if score >= 50:
        return "v-high"
    if score >= 30:
        return "v-medium"
    return "v-low"


def render_result(res):
    exp = res.explanation
    st.divider()
    st.subheader("Analysis Result")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Risk Score", f"{exp.overall_risk_score} / 100")
    with col2:
        st.metric("Phase", exp.phase.replace("_", " ").title())
    with col3:
        st.metric("Escalated", "Yes" if res.escalated else "No")

    cls = verdict_class(exp.overall_risk_score)
    st.markdown(
        f"<div class='verdict-box {cls}'>"
        f"<div style='font-size:1.25rem;font-weight:700;'>{exp.threat_verdict}</div>"
        f"<div class='small'>Deepfake: {exp.deepfake_verdict or 'n/a'} "
        f"| score: {exp.deepfake_spoof_score if exp.deepfake_spoof_score is not None else 'n/a'}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Stage 1 details
    with st.expander("Stage 1 - Acoustic & Diarization", expanded=False):
        s1 = res.stage1
        st.write(f"Duration: {s1.duration_seconds:.2f}s | Segments: {len(s1.segments)}")
        st.write(f"Overall urgency: {s1.overall_urgency}")
        st.write(f"Caller segments: {len(s1.caller_segments)} | User segments: {len(s1.user_segments)}")
        if s1.deepfake_spoof_score is not None:
            st.write(f"Deepfake spoof score: {s1.deepfake_spoof_score:.3f} ({s1.deepfake_verdict})")
        for seg in s1.segments[:6]:
            st.caption(
                f"{seg.speaker} [{seg.start:.1f}s-{seg.end:.1f}s] "
                f"urgency={seg.prosody['urgency_score'] if seg.prosody else 'n/a'}"
            )

    # Stage 3 triage
    with st.expander("Stage 3 - Triage Details", expanded=False):
        t = res.triage
        st.write(f"Overall risk: {t.overall_risk} | Level: {t.risk_level}")
        st.write(f"Asymmetric rule: {t.asymmetry[0]} (base {t.asymmetry[1]})")
        st.write(f"PII redacted: {len(t.pii_matches)} span(s)")
        if t.tactics_detected:
            st.write("Tactics detected:")
            for td in t.tactics_detected:
                st.markdown(
                    f"<div class='tactic-card'><b>{td['tactic']}</b> "
                    f"(confidence {td['confidence']})</div>",
                    unsafe_allow_html=True,
                )

    # Stage 4 explanation
    with st.expander("Stage 4 - Cognitive Explanation Card", expanded=True):
        for td in exp.tactics_detected:
            st.markdown(
                f"<div class='tactic-card'>"
                f"<b>{td.tactic}</b> (confidence {td.confidence})<br>"
                f"<span class='small'><i>\"{td.exact_quote}\"</i> [{td.timestamp}]</span><br>"
                f"{td.psychological_explanation}</div>",
                unsafe_allow_html=True,
            )
        st.markdown("**Reality check:**")
        for f in exp.reality_check_facts:
            st.write("• " + f)
        st.markdown("**Recommended steps:**")
        for s in exp.recommended_verification_steps:
            st.write("• " + s)

    # Raw JSON
    with st.expander("Raw JSON output (schema)", expanded=False):
        st.code(json.dumps(exp.model_dump(), indent=2), language="json")


@st.cache_resource(show_spinner=False)
def get_pipeline(force_stub: bool, model_name: str, language: str):
    """Cache the pipeline so Whisper is loaded once per configuration."""
    return ScamAnalyzerPipeline(
        sample_rate=16000,
        tau=0.70,
        deepfake_checkpoint=None,
        deepfake_device="cpu",
        asr_model=model_name,
        asr_language=None if language == "Auto" else language,
        asr_force_stub=force_stub,
        slm_backend=None,
        slm_model_path=None,
    )


if uploaded is not None:
    # Preserve the original extension so the pipeline can pick the right decoder
    # (soundfile for wav/flac/ogg, ffmpeg for mp4/m4a/aac/webm).
    suffix = Path(uploaded.name).suffix.lower() or ".wav"
    # A fresh private directory per rerun avoids cross-user/process collisions.
    with tempfile.TemporaryDirectory(prefix="scam_analyzer_upload_") as upload_dir:
        tmp_path = Path(upload_dir) / f"uploaded{suffix}"
        tmp_path.write_bytes(uploaded.read())
        preview_fmt = uploaded.type or "audio/wav"
        if preview_fmt == "video/mp4":
            preview_fmt = "audio/mp4"
        try:
            st.audio(str(tmp_path), format=preview_fmt)
        except Exception:
            st.caption(f"Preview unavailable for {suffix}; analysis will still run.")

        if st.button("Analyze call", type="primary"):
            with st.spinner("Running four-stage pipeline..."):
                try:
                    pipe = get_pipeline(use_demo_transcript, asr_model, asr_lang)
                    result = pipe.analyze_file(str(tmp_path), run_deepfake=run_deepfake)
                    render_result(result)
                    st.success("Analysis complete.")
                except Exception as e:
                    st.error(f"Pipeline error: {e}")
                    st.exception(e)
else:
    st.info("Upload a call recording to begin. Demo mode uses a built-in ASR stub and "
            "deterministic explanation templates, so no model weights or API keys are required.")
