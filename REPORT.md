# Scam Analyzer Mobile — Technical & Validation Report

**Low-Compute On-Device & Containerized Social-Engineering + Audio Deepfake Analyzer**

---

## 1. Abstract

Voice-based social engineering ("digital arrest" coercion, KYC/OTP fraud, fake bank/Amazon robocalls) and AI voice-cloning scams exploit acute psychological urgency ("amygdala hijack") before victims can pause or verify claims. Conventional spam blockers rely solely on caller-ID blocklists and fail against spoofed numbers, newly registered VoIP lines, or synthetic voices.

**Scam Analyzer Mobile** is a low-compute, privacy-first, machine-independent defense-in-depth system combining **acoustic deepfake forensics** (`ResNet18 + Bi-GRU + Attention`) with a **four-stage cascading cognitive social-engineering funnel** (`VAD → Edge ASR → Deterministic PII Excision & Semantic Triage → Grammar-Constrained Cognitive Explanation`). Heavy Stage 4 explanation runs only when Stage 3 calibrated risk crosses escalation threshold `τ = 0.70` (`fast_path` vs. `deep_path`), delivering instant caution banners within milliseconds and full second-person psychological deconstruction cards—complete with quote-bound evidence, reality-check facts, and Cyber Crime Helpline (`1930` / `cybercrime.gov.in`) verification steps—before the victim shares an OTP or transfers funds.

---

## 2. System Explanation & Core Functionalities

### 2.1 Four-Stage Cascading Gated Funnel

1. **Stage 1 — Acoustic Gate (`src/stage1_acoustic.py` & `src/deepfake/`):**
   - **Voice Activity Detection (VAD):** Supports `silero_v5` when available with a noise-floor-guarded energy VAD fallback (`peak < 1e-3` or `RMS < 5e-4` returns empty segments so silence never triggers false alerts).
   - **Prosody Extraction (`src/utils.py`):** Computes speech-rate proxy (rising energy transitions per minute) and autocorrelation F0 pitch variance to quantify vocal urgency (`0.0–1.0`).
   - **Diarization & Stage 1A Deepfake Spoof Scoring:** Labels speaker turns (`[CALLER_1]`, `[USER]`) and evaluates caller segments `>= 0.5 s` using `CRNNWithAttn` (`ResNet18 + Bi-GRU + AttentionPool`) on peak-normalized 4 s tiled dB Mel spectrograms.
2. **Stage 2 — Multilingual Edge ASR (`src/stage2_asr.py`, `src/asr_models.py`):**
   - Uses `faster-whisper` (INT8 CPU, `tiny.en` / `tiny`) or optional `sherpa-onnx` Whisper ONNX models.
   - Aligns transcripts at **word granularity (`word_timestamps=True`)** to VAD speaker turns so long Whisper segments are never duplicated across `[CALLER_1]` and `[USER]`.
   - Production-safe empty-ASR behavior: silence/non-speech remains empty unless `demo_mode` / `force_stub` is explicitly activated.
3. **Stage 3 — Deterministic PII Excision & Semantic Triage (`src/stage3_triage.py`, `src/utils.py`):**
   - **MaskFlow-style Checksum PII Redaction:** Deterministically excises Aadhaar (Verhoeff $D_5$ checksum), Credit/Debit Cards (Luhn checksum), PAN, IFSC, GSTIN, UPI VPAs, Emails, and Indian Mobile numbers with non-overlapping span priority resolution (`<AADHAAR_1>`, `<UPI_VPA_1>`, etc.).
   - **Lexical + Semantic Scoring:** Combines an `AhoCorasick` automaton with word-boundary regexes across five social-engineering tactics (*Authority Impersonation*, *Artificial Urgency & Scarcity*, *Technical / Financial Extraction*, *Coercive Isolation*, *Reciprocity & Good Cop / Bad Cop*) across English, Hinglish, and IVR patterns, plus legitimate bank anti-fraud advisory guardrails (`"we will never ask for OTP"`).
   - **Asymmetric Action Rule & Deepfake Fusion:** Escalates when `Urgency + Authority + (Secret-Keeping OR Off-Channel Migration OR Money/OTP Request)` fires or when high acoustic spoof score (`>= 0.80`) coincides with financial/urgency cues.
4. **Stage 4 — Cognitive Tactical Explainer (`src/stage4_explainer.py`, `src/schema.py`):**
   - Supports local `llama.cpp` inference constrained by a flat, non-recursive `GBNF_GRAMMAR`, with a deterministic Cognitive Deconstructor fallback.
   - Emits schema-validated `AnalyzerOutput` JSON binding each detected tactic to its exact sanitized quote and real segment timestamp (`MM:SS - MM:SS`).

### 2.2 Real-Time Streaming, Clients & Portability

- **Cross-Turn Rolling Context (`src/streaming.py`):** `TurnDetector` buffers fractional PCM frames without sample drops and caps utterance duration (`15 s`). `StreamingScamAnalyzer` maintains a bounded 10-turn rolling call history so multi-turn manipulation accumulates rather than resetting on each pause.
- **FastAPI Server (`src/realtime_server.py`):** Loads shared models once during `lifespan`, runs inference off the event loop via `asyncio.to_thread`, and exposes `WS /ws/analyze`, `POST /analyze` (up to 50 MB audio/video uploads decoded via `soundfile`/`ffmpeg`), `GET /health`, and `GET /stats/{conn_id}`.
- **React Native Mobile App (`mobile_app/App.js`):** Captures 16 kHz mono PCM16 speakerphone audio via `react-native-audio-record`, converts to normalized `Float32Array` buffers, streams over built-in `WebSocket` to an in-app configurable server URL, and renders caution banners, critical full-screen alerts, and turn history.
- **Machine-Independent Configuration & Docker (`src/config.py`, `docker/`):** Resolves paths via `SCAM_ANALYZER_HOME` / `cwd` / package root, normalizes dataset manifests to POSIX paths, and runs identically anywhere via `docker compose up`.

---

## 3. System Architecture

![Four-Stage Cascading Gated Funnel Architecture](docs/screenshots/01_architecture_diagram.png)

The architecture separates **compliant OS/client audio acquisition** from the **four-stage inference core**, allowing identical detection logic to run on a local workstation, inside a Docker container, or behind a mobile WebSocket stream.

---

## 4. Data Flow

![End-to-End Real-Time & Forensic Batch Data Flow](docs/screenshots/02_dataflow_diagram.png)

- **Mode A (Real-Time Preventive Streaming):** 200 ms PCM chunks stream over WebSocket → `TurnDetector` detects 600 ms silence boundaries → Stages 1 & 2 analyze the new turn → Stage 3 evaluates rolling cross-turn history → pushes `benign` (< 30), `caution` (30–69, `fast_path`), or full-screen `critical` overlay (≥ 70, `deep_path`).
- **Mode B (Forensic Batch Analysis):** Uploaded `.wav`/`.mp3`/`.mp4`/`.m4a` files are decoded to 16 kHz mono PCM (`soundfile` or `ffmpeg`) → processed through Stages 1–4 → displayed in Streamlit or returned by `POST /analyze` as exportable `AnalyzerOutput` JSON.

---

## 5. Models & Tech Stack (and Why Each Was Chosen)

| Layer | Technology / Model | Why Chosen |
|---|---|---|
| **Deepfake Forensics (Stage 1A)** | `CRNNWithAttn` (ResNet18 + Bi-GRU + Attention Pooling on 64-bin dB Mel spectrograms) | Lightweight (~11.7M params / 46.9 MB), runs on CPU in tens of milliseconds per 4 s window, and captures both spectral vocoder artifacts (CNN) and temporal discontinuities (Bi-GRU). |
| **Voice Activity & Prosody (Stage 1B)** | Silero VAD v5 / Energy VAD + Autocorrelation F0 | Zero cloud calls, deterministic noise-floor protection, and minimal RAM footprint on mobile/CPU. |
| **Edge ASR (Stage 2)** | `faster-whisper` (`tiny.en` / `tiny` INT8) & `sherpa-onnx` | CTranslate2 INT8 quantization runs real-time CPU transcription offline with word-level timestamps (`word_timestamps=True`); `sherpa-onnx` provides the mobile ONNX path. |
| **PII Excision & Triage (Stage 3)** | Verhoeff / Luhn checksums + Aho-Corasick + Word-Boundary Regex + Asymmetric Rule | Sub-millisecond deterministic excision prevents sensitive PII from reaching Stage 4 SLMs; asymmetric rule + word-boundary patterns prevent benign bank advisories from false-triggering. |
| **Cognitive Explanation (Stage 4)** | `llama.cpp` (`GBNF_GRAMMAR`) + Cognitive Deconstructor Template | Flat GBNF grammar guarantees parseable JSON matching `AnalyzerOutput`; deterministic template fallback ensures zero-latency offline reliability when no GGUF SLM is mounted. |
| **API & Streaming Backend** | FastAPI + Uvicorn + WebSockets + `asyncio.to_thread` | Async WebSocket streaming combined with worker-thread model inference prevents blocking heartbeats across concurrent call sessions. |
| **Forensic UI & Mobile Client** | Streamlit + React Native (`0.73.6`, `react-native-audio-record`) | Rapid analyst inspection in Streamlit; compliant speakerphone-assisted live PCM capture on Android/iOS where OS sandboxes block silent cellular PSTN recording. |
| **Packaging & Portability** | Docker (`python:3.11-slim`, CPU PyTorch + `ffmpeg`) + Pydantic `AppConfig` | Eliminates WSL/host OS path mismatches and provides reproducible single-command deployment across Windows, macOS, and Linux. |

---

## 6. Use Cases & Applications

1. **Real-Time "Digital Arrest" & Authority-Impersonation Prevention:** Alerts victims *mid-call* when callers impersonate CBI, RBI, Cyber Crime, Customs, or TRAI officers and demand Skype/WhatsApp isolation or "forensic supervision transfers."
2. **OTP / Remote-Access Extraction Defense:** Detects sudden shifts toward OTP, UPI PIN, CVV, AnyDesk/TeamViewer/RustDesk screen-sharing requests and pushes immediate counter-instructions.
3. **AI Voice-Cloning (Deepfake) Verification:** Flags synthetic vocoder artifacts in "family emergency" or impersonated executive calls and fuses acoustic spoof scores with urgency/money cues.
4. **Post-Call Cybercrime Triage & Reporting (1930 / `cybercrime.gov.in`):** Produces PII-redacted transcripts, quote-bound evidence with timestamps, and downloadable `AnalyzerOutput` JSON reports suitable for cyber-cell incident submission or bank fraud desks.
5. **Robocall / IVR Scam Screening:** Identifies automated Amazon/courier order & credit-card payment IVR lures (`1006849_normalized.wav`, `Voicemail...mp4`).
6. **Multilingual & Code-Switched Call Centers / Elder Care:** Supports English, Hindi, and Gujarati deepfake detection alongside Hinglish lexical patterns to protect vulnerable senior citizens.

---

## 7. Dataset Engineering & Resolution of Identified Limitations

An initial audit of the project's dataset revealed **two critical limitations** in [`data/multilingual/manifest.csv`](file:///C:/nfsu/aics/scam-analyzer-mobile/data/multilingual/manifest.csv):

1. **Single-Attack Bias in ASVspoof 2019:** `real_dataset.py` previously fetched rows sequentially from `offset=0`, causing 100% of `train` and `validation` spoofs to come from a single attack (`A01`), yielding **`0.00` recall** on unseen Voice Conversion attacks (`A17–A19`) in `test`.
2. **Hindi/Gujarati Source-Confounding & Speaker Leakage:** All real `hi`/`gu` clips came from `FLEURS` and all spoof `hi`/`gu` clips came from `IndicSynth` (`freevc24` only), while 2 speaker IDs leaked across splits.

**Implemented Resolutions:**
- Stratified [`real_dataset.py`](file:///C:/nfsu/aics/scam-analyzer-mobile/src/deepfake/real_dataset.py) across the full split range so `train` (`150`/system) and `validation` (`50`/system) cover **all 6 attacks (`A01–A06`, TTS + VC)** evenly, evaluated against all **13 unseen attacks (`A07–A19`)**.
- Updated [`multilingual_dataset.py`](file:///C:/nfsu/aics/scam-analyzer-mobile/src/deepfake/multilingual_dataset.py) to sample `IndicSynth` across both **`freevc24`** (VC) and **`xtts_v2`** (zero-shot TTS), added **`SPRINGLab/IndicTTS-Hindi`** & **`IndicTTS_Gujarati`** (the studio real-speech domain behind `IndicSynth`), parsed real `FLEURS` speaker IDs from `.tsv`, and enforced **zero speaker leakage** across `train`/`validation`/`test`.
- Upgraded [`train_real.py`](file:///C:/nfsu/aics/scam-analyzer-mobile/src/deepfake/train_real.py) with silence trimming, G.711 $\mu$-law companding, room echo, 300–3400 Hz bandpass, 8 kHz codec resampling, `SpecAugment`, class-balanced `pos_weight`, and validation F1 threshold calibration (`0.31`).

---

## 8. Performance Matrices & Empirical Validation

![Model Performance Matrices](docs/screenshots/06_model_performance_matrices.png)

### 8.1 Stage 1A Deepfake Detector — Rebuilt Speaker-Disjoint Dataset (`4,946` clips; `test n = 970`)

| Metric / Slice | Clips (`n`) | ROC-AUC | EER | Precision (`@0.31`) | Recall (`@0.31`) | F1 (`@0.31`) |
|---|---:|---:|---:|---:|---:|---:|
| **Validation (all)** | 989 | 0.932 | 15.78% | — | — | 0.858 |
| **Test — Overall (`en+hi+gu`)** | **970** | **0.8246** | 25.15% | **0.8043** | **0.6660** | **0.7287** |
| **Test — English (`ASVspoof` + `scam_calls`)** | 652 | 0.7639 | 30.06% | 0.7143 | 0.6000 | 0.6522 |
| **Test — Hindi (`IndicSynth` vs `IndicTTS`+`FLEURS`)** | 159 | **0.9578** | **11.93%** | **0.9744** | **0.7600** | **0.8539** |
| **Test — Gujarati (`IndicSynth` vs `IndicTTS`+`FLEURS`)** | 159 | **0.9203** | **18.32%** | **0.9167** | **0.7700** | **0.8370** |

*Stage 1A Confusion Matrix (`n = 970`, calibrated threshold `0.31`):* `TN = 389`, `FP = 81`, `FN = 167`, `TP = 333` (`Accuracy = 74.43%`).

### 8.2 Before vs. After Unseen Attack & Real Audio Generalization (`@0.50`)

| Target / Attack Type | Before (`A01`-only train) | After (`A01–A06` + `IndicTTS` + `xtts_v2`) |
|---|---|---|
| **ASVspoof `A17` (Unseen Voice Conversion)** | 0.00 recall | **0.96 recall** |
| **ASVspoof `A18` (Unseen Voice Conversion)** | 0.00 recall | **0.52 recall** |
| **ASVspoof `A19` (Unseen Voice Conversion)** | 0.00 recall | **0.83 recall** |
| **ASVspoof `A13` / `A14` / `A15` / `A16`** | 0.14 / 0.20 / 0.26 / 0.10 | **0.57 / 0.43 / 0.43 / 0.46** |
| **`IndicSynth` `freevc24` (`gu` / `hi`)** | — | **0.98 / 1.00** |
| **`IndicSynth` `xtts_v2` (`gu` / `hi`)** | — | **0.52 / 0.46** (`0.72 / 0.84` @0.03) |
| **`IndicTTS` Studio Real (`gu` / `hi`, FP rate)** | — | **0.00 / 0.00** |
| **`1006849_normalized.wav` (Real Amazon scam recording)** | `0.0005` (`human`) | **`0.0060` (`human`)** |
| **`Voicemail ... Jio_261119_184628.m4a.mp4` (Real spam voicemail)** | `0.2761` (`human`) | **`0.0069` (`human`)** |

### 8.3 Stage 3 Cognitive Triage Validation (`12` Curated Scam & Benign Cases)

- **Accuracy:** `1.000` · **Precision:** `1.000` · **Recall:** `1.000` · **F1:** `1.000` · **ROC-AUC:** `1.000`
- Confirmed zero false positives on everyday conversations, `"your dentist appointment is confirmed"` (word-boundary guard against `"fir"`), and legitimate bank anti-fraud advisories (`"We will never ask for OTP"`), while flagging Digital Arrest, UPI/AnyDesk, Amazon IVR, and Hinglish SIM-block scams at `0.750–0.909` (`Critical`).

---

## 9. Proof of Work — Test & Runtime Screenshots

### 9.1 Full Automated Test Suite (`pytest`: 22/22 Passed) & Static Lint (`ruff`)

![Pytest 22/22 and Ruff Verification](docs/screenshots/03_pytest_and_ruff_proof.png)

### 9.2 Live FastAPI Server (`/health`, `POST /analyze` MP4) & Real-Time WebSocket Stream (`demo_stream.py`)

![Live FastAPI REST and WebSocket Demo Proof](docs/screenshots/04_live_websocket_and_docker_proof.png)

### 9.3 Live Streamlit Forensic UI & FastAPI OpenAPI Docs

![Live Streamlit Forensic UI](docs/screenshots/05_streamlit_ui_screenshot.png)

![FastAPI Swagger OpenAPI UI](docs/screenshots/05b_fastapi_swagger_ui.png)

*(Docker containerization was also verified independently via `docker compose -f docker/docker-compose.yml`: 15/15 containerized pipeline/streaming tests passed, `/health` returned `deepfake_loaded: true`, `POST /analyze` scored `62/100` on the WAV sample and `84/100` Critical on the Jio MP4 voicemail, and `demo_stream.py` succeeded inside the container.)*

---

## 10. Limitations & Future Scope

- **Speaker Diarization Fallback:** `Stage1AcousticGate.diarize` currently alternates speaker tags (`[CALLER_1]` / `[USER]`) after VAD; plugging in `pyannote-segmentation-3.0` INT8 + `WeSpeaker CAM++` owner voiceprint embeddings will eliminate speaker swaps during cross-talk.
- **On-Device SLM Weights:** Stage 4 ships with a GBNF-constrained `llama.cpp` integration ready, using deterministic templates when no `.gguf` model is configured; bundling a quantized `Qwen3-0.6B` / `Gemma-3-1B` GGUF enables full generative reasoning on 4–6 GB phones.
- **Native APK Compilation & Neural Stage 3 Classifier:** `mobile_app/` was fixed and JSON-validated, though full Android Gradle APK assembly requires an Android SDK environment; Stage 3 can likewise be upgraded by supplying an INT8 DeBERTa/MiniLM ONNX classifier path in `config.yaml`.

---

## 11. Conclusion

**Scam Analyzer Mobile** demonstrates that real-time, explainable call-scam defense is achievable without cloud audio uploads or heavyweight GPU servers. By uniting **speaker-disjoint, multi-attack acoustic deepfake forensics**, **word-aligned multilingual edge ASR**, **checksum-verified PII excision**, **word-boundary + asymmetric cognitive triage**, and **machine-independent Docker & React Native delivery**, the platform intercepts both synthetic AI voice clones and live human social engineering before financial harm occurs.
