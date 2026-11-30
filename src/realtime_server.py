"""
Real-time WebSocket & REST inference server for Scam Analyzer Mobile.

Features:
  - Loads models once in FastAPI lifespan and shares them across connections.
  - Runs synchronous PyTorch / Whisper inference in worker threads so the
    async event loop never stalls.
  - Exposes:
      * WS   /ws/analyze?demo=0|1   (16 kHz mono float32 PCM stream + JSON cmds)
      * POST /analyze               (multipart call recording upload)
      * GET  /health                (readiness & loaded backends)
      * GET  /stats/{conn_id}       (active session metrics)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import AppConfig, load_config
from pipeline import ScamAnalyzerPipeline
from streaming import RealTimeAlert, StreamingScamAnalyzer

logger = logging.getLogger("scam_analyzer.server")
if not logger.handlers:
    logging.basicConfig(
        level=os.environ.get("SCAM_ANALYZER_LOG_LEVEL", "INFO"),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
ALLOWED_AUDIO_EXTS = {
    ".wav", ".flac", ".mp3", ".mp4", ".m4a", ".aac", ".ogg", ".opus", ".webm",
}

analyzers: dict[int, StreamingScamAnalyzer] = {}


def _build_shared_pipeline(cfg: AppConfig) -> ScamAnalyzerPipeline:
    pipe = ScamAnalyzerPipeline.from_config(cfg, asr_force_stub=False)
    if not cfg.ui.demo_mode and not cfg.streaming.demo_mode:
        try:
            pipe.asr.load()
        except Exception as exc:
            logger.warning("Preloading ASR failed (will lazy-load): %s", exc)
    return pipe


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    app.state.config = cfg
    app.state.pipeline = await asyncio.to_thread(_build_shared_pipeline, cfg)
    logger.info(
        "Pipeline ready (deepfake=%s, asr=%s, slm=%s)",
        bool(app.state.pipeline.deepfake and app.state.pipeline.deepfake._loaded),
        app.state.pipeline.asr.backend,
        cfg.stage4.slm_backend or "template",
    )
    yield
    analyzers.clear()


app = FastAPI(
    title="Scam Analyzer Mobile - Real-Time Server",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = os.environ.get("SCAM_ANALYZER_CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in cors_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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


def _get_pipeline(ws_or_req_app) -> ScamAnalyzerPipeline:
    pipe = getattr(ws_or_req_app.state, "pipeline", None)
    if pipe is None:
        cfg = load_config()
        ws_or_req_app.state.config = cfg
        pipe = _build_shared_pipeline(cfg)
        ws_or_req_app.state.pipeline = pipe
    return pipe


@app.websocket("/ws/analyze")
async def analyze_stream(
    websocket: WebSocket,
    demo: Optional[bool] = Query(default=None),
):
    await websocket.accept()
    pipe = _get_pipeline(websocket.app)
    cfg: AppConfig = websocket.app.state.config
    demo_mode = cfg.streaming.demo_mode if demo is None else demo

    conn_id = id(websocket)
    analyzer = StreamingScamAnalyzer(
        sample_rate=cfg.streaming.sample_rate,
        tau=cfg.streaming.tau,
        turn_silence_ms=cfg.streaming.turn_silence_ms,
        min_speech_ms=cfg.streaming.min_speech_ms,
        max_utterance_s=cfg.streaming.max_utterance_s,
        enable_deepfake=cfg.streaming.enable_deepfake,
        demo_mode=demo_mode,
        max_history_turns=cfg.streaming.max_history_turns,
        pipeline=pipe,
    )
    analyzers[conn_id] = analyzer

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                data = message["bytes"]
                # Align to 4-byte float32 boundary
                usable = len(data) - (len(data) % 4)
                if usable <= 0:
                    continue
                samples = np.frombuffer(data[:usable], dtype=np.float32).copy()
                if samples.size == 0:
                    continue
                ts_ms = time.time() * 1000.0
                alerts = await asyncio.to_thread(analyzer.feed_audio_all, samples, ts_ms)
                for alert in alerts:
                    await websocket.send_json(_alert_to_dict(alert))

            elif "text" in message and message["text"] is not None:
                try:
                    ctrl = json.loads(message["text"])
                except json.JSONDecodeError:
                    await websocket.send_json({"cmd": "error", "detail": "invalid json"})
                    continue
                cmd = ctrl.get("cmd")
                if cmd == "config":
                    if "demo_mode" in ctrl:
                        analyzer.demo_mode = bool(ctrl["demo_mode"])
                    await websocket.send_json(
                        {"cmd": "config", "demo_mode": analyzer.demo_mode}
                    )
                elif cmd == "reset":
                    analyzer.reset_session()
                    await websocket.send_json({"cmd": "reset", "ok": True})
                elif cmd == "stats":
                    await websocket.send_json(
                        {"cmd": "stats", "data": analyzer.stats()}
                    )
                elif cmd == "ping":
                    await websocket.send_json({"cmd": "pong", "ts_ms": time.time() * 1000.0})
                elif cmd == "finish":
                    alert = await asyncio.to_thread(analyzer.finish_stream)
                    if alert:
                        await websocket.send_json(_alert_to_dict(alert))
                    break

    except WebSocketDisconnect:
        pass
    finally:
        try:
            await asyncio.to_thread(analyzer.finish_stream)
        except Exception:
            pass
        analyzers.pop(conn_id, None)


@app.post("/analyze")
async def analyze_recording(
    file: UploadFile = File(...),
    run_deepfake: bool = Form(True),
    demo_mode: bool = Form(False),
):
    pipe = _get_pipeline(app)
    filename = file.filename or "recording.wav"
    suffix = Path(filename).suffix.lower() or ".wav"
    if suffix not in ALLOWED_AUDIO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{suffix}'. Allowed: {sorted(ALLOWED_AUDIO_EXTS)}",
        )

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
        )

    with tempfile.TemporaryDirectory(prefix="scam_analyzer_api_") as tmp_dir:
        tmp_path = Path(tmp_dir) / f"upload{suffix}"
        tmp_path.write_bytes(payload)
        try:
            res = await asyncio.to_thread(
                pipe.analyze_file,
                str(tmp_path),
                run_deepfake,
                True if demo_mode else None,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "analysis": res.explanation.model_dump() if res.explanation else None,
        "escalated": res.escalated,
        "asr_language": res.asr.language,
        "asr_backend": res.asr.backend,
        "sanitized_transcript": res.triage.sanitized_transcript,
        "pii_redacted_count": len(res.triage.pii_matches),
        "duration_seconds": res.stage1.duration_seconds,
    }


@app.get("/health")
async def health():
    pipe = _get_pipeline(app)
    cfg: AppConfig = app.state.config
    return {
        "status": "ok",
        "deepfake_loaded": bool(pipe.deepfake and pipe.deepfake._loaded),
        "asr_backend": pipe.asr.backend,
        "slm_backend": cfg.stage4.slm_backend or "template",
        "active_sessions": len(analyzers),
    }


@app.get("/stats/{conn_id}")
async def stats(conn_id: int):
    ana = analyzers.get(conn_id)
    if ana is None:
        return JSONResponse(status_code=404, content={"error": "not found"})
    return ana.stats()


if __name__ == "__main__":
    import uvicorn

    cfg = load_config()
    uvicorn.run(app, host=cfg.streaming.ws_host, port=cfg.streaming.ws_port)
