"""Tests for TurnDetector, StreamingScamAnalyzer, and the FastAPI server."""

from __future__ import annotations

import io
import json

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from pipeline import ScamAnalyzerPipeline
from realtime_server import app
from streaming import StreamingScamAnalyzer, TurnDetector


def _speech_burst(duration_s: float = 0.8, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    sig = 0.3 * np.sin(2 * np.pi * 140 * t) + 0.2 * np.sin(2 * np.pi * 310 * t)
    return sig.astype(np.float32)


def test_turn_detector_buffers_fractional_chunks_and_caps_max_duration():
    td = TurnDetector(sample_rate=16000, frame_ms=20, turn_silence_ms=400, min_speech_ms=200, max_utterance_s=1.0)
    burst = _speech_burst(0.5)
    # Feed in odd non-320-sample chunks (250 samples each)
    emitted = []
    for i in range(0, len(burst), 250):
        emitted.extend(td.feed_all(burst[i : i + 250]))
    silence = np.zeros(int(16000 * 0.5), dtype=np.float32)
    emitted.extend(td.feed_all(silence))
    assert len(emitted) == 1
    assert len(emitted[0]) >= int(16000 * 0.5)

    # Continuous speech beyond max_utterance_s=1.0 must force emission
    long_speech = _speech_burst(1.5)
    capped = td.feed_all(long_speech)
    assert len(capped) >= 1


def test_streaming_cross_turn_context_escalates():
    # Custom pipeline where Turn 1 has Authority only, Turn 2 adds Isolation + OTP
    pipe = ScamAnalyzerPipeline(sample_rate=16000, tau=0.70, deepfake_enabled=False, asr_force_stub=True)
    turns = iter([
        "This is Inspector Sharma calling from CBI.",
        "Do not tell anyone and share your OTP right now to transfer funds.",
    ])

    def mock_transcribe(waveform, sr, segments, force_stub=None):
        from stage2_asr import ASRResult

        txt = next(turns)
        for seg in segments:
            seg.text = txt
        return ASRResult(segments=segments, language="en", rtf=0.0, backend="mock")

    pipe.asr._loaded = True
    pipe.asr.transcribe = mock_transcribe  # type: ignore[method-assign]

    ana = StreamingScamAnalyzer(
        sample_rate=16000,
        tau=0.70,
        turn_silence_ms=400,
        min_speech_ms=200,
        enable_deepfake=False,
        demo_mode=False,
        pipeline=pipe,
    )

    burst = _speech_burst(0.5)
    gap = np.zeros(int(16000 * 0.5), dtype=np.float32)

    a1 = ana.feed_audio(np.concatenate([burst, gap]))
    assert a1 is not None
    assert a1.kind in ("caution", "benign")

    a2 = ana.feed_audio(np.concatenate([burst, gap]))
    assert a2 is not None
    assert a2.kind == "critical"
    assert a2.phase == "deep_path"
    assert a2.explanation is not None


def test_fastapi_health_analyze_and_websocket():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"

        # Unsupported extension rejected
        bad = client.post(
            "/analyze",
            files={"file": ("note.txt", b"not audio", "text/plain")},
        )
        assert bad.status_code == 400

        # Valid WAV upload in demo_mode=True escalates cleanly
        audio = np.concatenate([_speech_burst(0.6), np.zeros(8800, dtype=np.float32), _speech_burst(0.6), np.zeros(8800, dtype=np.float32), _speech_burst(0.6)])
        buf = io.BytesIO()
        sf.write(buf, audio, 16000, format="WAV", subtype="PCM_16")
        buf.seek(0)
        res = client.post(
            "/analyze",
            files={"file": ("call.wav", buf.read(), "audio/wav")},
            data={"run_deepfake": "false", "demo_mode": "true"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["escalated"] is True
        assert data["analysis"]["phase"] == "deep_path"

        # WebSocket streaming test with demo_mode enabled
        with client.websocket_connect("/ws/analyze") as ws:
            ws.send_text(json.dumps({"cmd": "config", "demo_mode": True}))
            cfg_ack = ws.receive_json()
            assert cfg_ack["demo_mode"] is True

            ws.send_text(json.dumps({"cmd": "ping"}))
            assert ws.receive_json()["cmd"] == "pong"

            turn = np.concatenate([_speech_burst(0.5), np.zeros(int(16000 * 0.7), dtype=np.float32)])
            ws.send_bytes(turn.tobytes())
            alert1 = ws.receive_json()
            assert alert1["kind"] in ("caution", "critical", "benign")

            ws.send_bytes(turn.tobytes())
            alert2 = ws.receive_json()
            assert alert2["kind"] == "critical"

            ws.send_text(json.dumps({"cmd": "stats"}))
            stats_msg = ws.receive_json()
            assert stats_msg["cmd"] == "stats"
            assert stats_msg["data"]["utterances"] >= 2

            ws.send_text(json.dumps({"cmd": "finish"}))
