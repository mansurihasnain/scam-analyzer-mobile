"""
Real-time WebSocket server for the Scam Analyzer Mobile pipeline.

Receives 16 kHz mono PCM audio chunks from a mobile app over WebSocket,
runs the four-stage streaming pipeline per caller turn, and pushes
preventive alerts (caution / critical / benign) back to the client.

Run:
    pip install -e .
    python src/realtime_server.py

Optional environment variables:
    SCAM_ANALYZER_HOST   bind address (default: 0.0.0.0)
    SCAM_ANALYZER_PORT   bind port (default: 8000)
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from streaming import RealTimeAlert, StreamingScamAnalyzer

app = FastAPI(title="Scam Analyzer Mobile - Real-Time Server")

# One analyzer per WebSocket connection (isolated session)
analyzers: dict[int, StreamingScamAnalyzer] = {}


def _alert_to_dict(alert: RealTimeAlert) -> dict:
    return {
        "kind": alert.kind,
        "risk_score": alert.risk_score,
        "verdict": alert.verdict,
        "phase": alert.phase,
        "tactics": alert.tactics,
        "explanation": alert.explanation,
        "deepfake": alert.deepfake,
        "timestamp_ms": alert.timestamp_ms,
        "raw_json": alert.raw_json,
    }


@app.websocket("/ws/analyze")
async def analyze_stream(websocket: WebSocket):
    await websocket.accept()
    conn_id = id(websocket)
    analyzers[conn_id] = StreamingScamAnalyzer(
        sample_rate=16000,
        tau=0.70,
        turn_silence_ms=600,
        enable_deepfake=True,
    )

    def on_alert(alert: RealTimeAlert):
        # Schedule the send on the event loop thread-safely
        asyncio.run_coroutine_threadsafe(
            websocket.send_json(_alert_to_dict(alert)), loop
        )

    loop = asyncio.get_event_loop()
    analyzers[conn_id].set_alert_callback(on_alert)

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            # Binary frame: raw float32 PCM (16 kHz mono) or JSON control
            if "bytes" in message and message["bytes"] is not None:
                data = message["bytes"]
                samples = np.frombuffer(data, dtype=np.float32)
                if samples.size == 0:
                    continue
                ts_ms = time.time() * 1000.0
                analyzers[conn_id].feed_audio(samples, ts_ms)

            elif "text" in message and message["text"] is not None:
                try:
                    ctrl = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue
                if ctrl.get("cmd") == "finish":
                    alert = analyzers[conn_id].finish_stream()
                    if alert:
                        await websocket.send_json(_alert_to_dict(alert))
                    break
                elif ctrl.get("cmd") == "stats":
                    await websocket.send_json(
                        {"cmd": "stats", "data": analyzers[conn_id].stats()}
                    )

    except WebSocketDisconnect:
        pass
    finally:
        # Flush any remaining utterance on disconnect
        try:
            alert = analyzers[conn_id].finish_stream()
            if alert:
                await websocket.send_json(_alert_to_dict(alert))
        except Exception:
            pass
        analyzers.pop(conn_id, None)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/stats/{conn_id}")
async def stats(conn_id: int):
    ana = analyzers.get(conn_id)
    if ana is None:
        return JSONResponse(status_code=404, content={"error": "not found"})
    return ana.stats()


if __name__ == "__main__":
    import os

    import uvicorn

    # Defaults preserve the mobile-app workflow; override with environment
    # variables when binding to a different interface/port is required.
    host = os.environ.get("SCAM_ANALYZER_HOST", "0.0.0.0")
    port = int(os.environ.get("SCAM_ANALYZER_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
