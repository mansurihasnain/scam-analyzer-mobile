"""
Demo: Generate synthetic scam-call audio and stream it to the real-time
WebSocket server to verify end-to-end preventive detection.

Usage:
    # Terminal 1: start the server
    pip install -e .
    python src/realtime_server.py

    # Terminal 2: run this demo
    python src/demo_stream.py

Set WS_URL to point at a non-local server, e.g.
    WS_URL=ws://<host>:8000/ws/analyze python src/demo_stream.py
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import numpy as np
import websockets
from websockets.exceptions import ConnectionClosedError


SAMPLE_RATE = 16000
CHUNK_MS = 200
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_MS // 1000
WS_URL = os.environ.get("WS_URL", "ws://localhost:8000/ws/analyze")


def make_voiced_burst(duration_s: float = 0.6) -> np.ndarray:
    """Synthetic speech-like burst (formants + amplitude modulation)."""
    t = np.linspace(0, duration_s, int(SAMPLE_RATE * duration_s), endpoint=False)
    burst = (
        0.3 * np.sin(2 * np.pi * 120 * t)
        + 0.2 * np.sin(2 * np.pi * 300 * t)
    ) * (1 + 0.5 * np.sin(2 * np.pi * 6 * t))
    return burst.astype(np.float32)


def make_silence(duration_s: float) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * duration_s), dtype=np.float32)


def build_scam_call_audio() -> np.ndarray:
    """
    Build a 2-turn scam call. Each turn contains three voiced bursts separated
    by 550 ms gaps: short enough to stay inside one 600 ms VAD turn, but long
    enough for Stage 1 to emit separate speaker segments. With the demo ASR
    stub this yields three scripted utterances per turn (authority, isolation,
    financial extraction), which escalates to the deep path.

    Turns are separated by 900 ms silence (> 600 ms VAD turn threshold).
    """
    burst = make_voiced_burst(0.5)
    inner_gap = make_silence(0.55)
    turn = np.concatenate([burst, inner_gap, burst, inner_gap, burst])
    turn_gap = make_silence(0.9)
    parts = [turn, turn_gap, turn, turn_gap]
    return np.concatenate(parts).astype(np.float32)


async def stream_audio():
    audio = build_scam_call_audio()
    print(f"[demo] streaming {len(audio)/SAMPLE_RATE:.1f}s of synthetic scam call audio")
    print(f"[demo] connecting to {WS_URL} ...")

    async with websockets.connect(WS_URL) as ws:
        # Stream in 200 ms chunks (same as the mobile app)
        total_chunks = len(audio) // CHUNK_SAMPLES
        for i in range(0, len(audio), CHUNK_SAMPLES):
            chunk = audio[i : i + CHUNK_SAMPLES]
            if len(chunk) < CHUNK_SAMPLES:
                chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
            await ws.send(chunk.tobytes())

            # Wait for any alert pushed by the server
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
                alert = json.loads(msg)
                if "cmd" in alert:
                    continue
                print(f"\n>>> ALERT: {alert['kind'].upper()}")
                print(f"    Risk: {alert['risk_score']}/100 | Phase: {alert['phase']}")
                print(f"    Verdict: {alert['verdict']}")
                for t in alert.get("tactics", []):
                    print(f"    Tactic: {t['tactic']} ({t['confidence']:.2f})")
                    print(f"      Quote: {t['quote'][:70]}")
                    print(f"      Explanation: {t['explanation'][:80]}...")
                if alert.get("explanation"):
                    print(f"    Reality check: {alert['explanation']['reality_check_facts'][0]}")
                    print(f"    Step: {alert['explanation']['recommended_verification_steps'][0]}")
            except asyncio.TimeoutError:
                pass  # no alert this chunk

            # Small delay to simulate real-time streaming
            await asyncio.sleep(CHUNK_MS / 1000.0)

        # Finish stream
        await ws.send(json.dumps({"cmd": "finish"}))
        try:
            msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
            alert = json.loads(msg)
            if "kind" in alert:
                print(f"\n>>> FINAL ALERT: {alert['kind'].upper()} risk={alert['risk_score']}/100")
        except (asyncio.TimeoutError, websockets.exceptions.ConnectionClosedError):
            pass  # server may close after finish; that's expected

    print("\n[demo] stream complete.")


if __name__ == "__main__":
    asyncio.run(stream_audio())
