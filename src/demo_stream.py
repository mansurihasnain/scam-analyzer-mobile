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
import numpy as np
import websockets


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
    Build a 2-turn scam call. Each turn contains voiced bursts separated by
    550 ms gaps (inside one 600 ms VAD turn), separated across turns by 900 ms
    silence (> 600 ms VAD turn threshold).
    """
    burst = make_voiced_burst(0.5)
    inner_gap = make_silence(0.55)
    turn = np.concatenate([burst, inner_gap, burst, inner_gap, burst])
    turn_gap = make_silence(0.9)
    parts = [turn, turn_gap, turn, turn_gap]
    return np.concatenate(parts).astype(np.float32)


def _print_alert(alert: dict, prefix: str = "ALERT") -> None:
    print(f"\n>>> {prefix}: {alert['kind'].upper()}")
    print(f"    Risk: {alert['risk_score']}/100 | Phase: {alert['phase']}")
    print(f"    Verdict: {alert['verdict']}")
    for t in alert.get("tactics", []):
        print(f"    Tactic: {t['tactic']} ({t['confidence']:.2f}) [{t.get('timestamp', '')}]")
        if t.get("quote"):
            print(f"      Quote: {t['quote'][:70]}")
        print(f"      Explanation: {t['explanation'][:80]}...")
    if alert.get("explanation"):
        facts = alert["explanation"].get("reality_check_facts") or []
        steps = alert["explanation"].get("recommended_verification_steps") or []
        if facts:
            print(f"    Reality check: {facts[0]}")
        if steps:
            print(f"    Step: {steps[0]}")


async def stream_audio():
    audio = build_scam_call_audio()
    print(f"[demo] streaming {len(audio)/SAMPLE_RATE:.1f}s of synthetic scam call audio")
    print(f"[demo] connecting to {WS_URL} ...")

    async with websockets.connect(WS_URL) as ws:
        # Enable scripted demo utterances explicitly for synthetic audio
        await ws.send(json.dumps({"cmd": "config", "demo_mode": True}))
        await ws.recv()

        for i in range(0, len(audio), CHUNK_SAMPLES):
            chunk = audio[i : i + CHUNK_SAMPLES]
            if len(chunk) < CHUNK_SAMPLES:
                chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
            await ws.send(chunk.tobytes())

            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=0.05)
                alert = json.loads(msg)
                if "kind" in alert:
                    _print_alert(alert)
            except asyncio.TimeoutError:
                pass

            await asyncio.sleep(CHUNK_MS / 1000.0)

        await ws.send(json.dumps({"cmd": "finish"}))
        while True:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                alert = json.loads(msg)
                if "kind" in alert:
                    _print_alert(alert, prefix="FINAL ALERT")
            except (asyncio.TimeoutError, websockets.exceptions.ConnectionClosed):
                break

    print("\n[demo] stream complete.")


if __name__ == "__main__":
    asyncio.run(stream_audio())
