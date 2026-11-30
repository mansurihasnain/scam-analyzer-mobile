# Scam Analyzer Mobile

Low-compute, on-device **social-engineering scam analyzer** that combines:

1. **Audio deepfake detection** — ResNet18 + Bi-GRU with attention pooling
   (integrated from [mlvanguards/fraud-audio-detection](https://github.com/mlvanguards/fraud-audio-detection)),
   reporting 95–97% precision/recall on ASV Spoof 2019 + Orpheus data.
2. **Cognitive social-engineering analysis** — four-stage cascading gated funnel
   (VAD → edge multilingual ASR → PII excision + semantic triage → grammar-constrained
   SLM psychological explanation) modeled on the **Low-Compute Mobile Scam Analyzer
   Architecture** and the **Cognitive Social-Engineering Analyzer** design notes.

## What it does

Given a call recording (or live microphone audio on mobile), the pipeline:

* **Stage 1 — Acoustic Gate:** Voice activity detection (Silero VAD), prosodic urgency
  extraction (F0 pitch variance, speech rate), speaker diarization (caller vs. victim),
  and an **audio deepfake spoof score** (ResNet18 + Bi-GRU) on isolated caller segments.
* **Stage 2 — Edge ASR:** Transcribes active speech with a code-switched-capable model
  (demo uses faster-whisper; production targets sherpa-onnx with Swanada / IndicConformer /
  Whisper-Hindi2Hinglish for Indian English/Hinglish).
* **Stage 3 — PII excision + semantic triage:** Deterministic MaskFlow-style PII redaction
  (Verhoeff Aadhaar, Luhn cards, PAN, UPI, IFSC, GSTIN), an aho-corasick lexical scanner
  (280+ social-engineering patterns), and a calibrated multi-label tactic classifier
  (Authority, Urgency, Financial Extraction, Isolation). Escalates to Stage 4 when
  calibrated risk ≥ τ = 0.70. Applies the **asymmetric action rule** (Urgency + Authority +
  secret-keeping/off-channel migration/credential-or-money request = Critical).
* **Stage 4 — Cognitive explanation:** On-device SLM (Qwen3 / Llama 3.2 / Gemma / Phi-4,
  or OS Gemini Nano via AICore) with **GBNF grammar-constrained JSON** decoding emits the
  explainable manipulation card: quote-bound tactics, second-person psychological
  explanations, reality-check facts, and verification steps.

## Project structure

```
scam-analyzer-mobile/
├── pyproject.toml            # dependencies (torch, torchaudio, transformers, onnxruntime, streamlit, ...)
├── config.yaml               # pipeline thresholds & hardware-tier settings
├── README.md
├── docker/Dockerfile
├── NATIVE_INTEGRATION.md     (in native/) — Android/iOS wrapper guide
├── src/
│   ├── __init__.py
│   ├── pipeline.py           # four-stage orchestrator (fast_path / deep_path)
│   ├── schema.py             # AnalyzerOutput JSON schema + GBNF grammar
│   ├── utils.py              # PII redaction, aho-corasick, prosody, temperature scaling, asymmetric rule
│   ├── asr_models.py         # real sherpa-onnx ASR model download
│   ├── stage1_acoustic.py    # VAD, prosody, diarization, deepfake integration
│   ├── stage2_asr.py         # edge ASR interface (sherpa-onnx / faster-whisper + stub fallback)
│   ├── stage3_triage.py      # PII excision + semantic triage gate
│   ├── stage4_explainer.py   # cognitive SLM explanation with GBNF grammar
│   ├── deepfake/
│   │   ├── __init__.py
│   │   ├── models.py              # CRNNWithAttn (ResNet18 + Bi-GRU + attention)
│   │   ├── preprocess.py          # Mel spectrogram preprocessing
│   │   ├── inference.py           # spoof-probability inference
│   │   ├── training.py            # synthetic integration fixture -> best_model10.pth
│   │   ├── real_dataset.py        # balanced ASVspoof 2019 LA subset downloader
│   │   ├── multilingual_dataset.py # ASVspoof + IndicSynth + FLEURS + scam calls
│   │   ├── train_real.py          # trains on the real-data manifest
│   │   └── eval_checkpoint.py     # EER / precision / recall evaluation
│   └── ingestion/
│       ├── __init__.py
│       ├── base.py           # abstract ingestion adapter
│       ├── android.py        # FileObserver / CallScreeningService / AccessibilityService
│       └── ios.py            # Share Extension / Speakerphone / CallKit
├── native/
│   ├── android/
│   │   ├── java/com/scamanalyzer/
│   │   │   ├── ScamAnalyzerResult.kt
│   │   │   ├── ScamAnalyzerIngestion.kt
│   │   │   └── ScamAnalyzerPipelineService.kt
│   │   └── AndroidManifest.xml
│   ├── ios/
│   │   ├── ScamAnalyzerIngestion.swift
│   │   └── ScamAnalyzerShareExtension.swift
│   └── NATIVE_INTEGRATION.md
├── ui/
│   └── streamlit_app.py      # runnable demo UI
├── models/                   # checkpoints (only the default is committed)
│   └── best_model_real.pth   # shipped real-data + channel-augmented detector
├── models/asr/               # downloaded sherpa-onnx ASR model(s), gitignored
└── tests/
    ├── test_pipeline.py
    └── test_deepfake.py
```

## Quick start (local demo)

```bash
cd scam-analyzer-mobile
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Run the Streamlit demo. The shipped checkpoint is auto-loaded; no API keys needed.
streamlit run ui/streamlit_app.py
```

The demo auto-loads `models/best_model_real.pth` (deepfake spoof score);
downloads/uses a real `tiny.en` ASR model via faster-whisper, and falls back to a
built-in ASR stub + deterministic explanation templates — so it runs fully offline.
Upload any `.wav`/`.flac`/`.mp3`/`.mp4`/`.m4a`/`.aac`/`.ogg` call recording to
see the full pipeline output. MP4/M4A/AAC/WebM are transcoded to 16 kHz mono WAV
with ffmpeg (install `ffmpeg` if it is missing).

---

## Step-by-step demos

### Demo A — Without the APK (recommended first)

This path demonstrates the **entire pipeline and the real-time alerting backend**
on a PC only. No Android SDK, emulator, or phone is needed.

**1. Install Python dependencies**

```bash
cd scam-analyzer-mobile
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .        # includes the WebSocket server dependencies
```

If the CPU-only torch install is preferred (smaller, no CUDA wheels):

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio
```

**2. (Optional) Prepare a call recording**

Personal call recordings are intentionally **not committed** to this repository.
Supply your own `.wav`/`.mp3`/`.m4a`/`.mp4` recording. If you have an `.mp4` with
an audio track, convert it to WAV first:

```bash
ffmpeg -y -i my_call.mp4 -ar 16000 -ac 1 -c:a pcm_s16le demo_call.wav
```

**3. Start the realtime WebSocket server (terminal 1)**

```bash
python src/realtime_server.py
```

Expected: `Uvicorn running on http://0.0.0.0:8000`. Verify with
`curl http://localhost:8000/health` → `{"status":"ok"}`.

**4a. Run the streaming demo client (terminal 2)** — proves preventive alerting:

```bash
python src/demo_stream.py
```

This streams two synthetic caller turns (authority impersonation → financial
extraction) as 200 ms PCM chunks and prints each alert pushed by the server:

```
>>> ALERT: CRITICAL  Risk: 91/100 | Phase: deep_path
    Verdict: Critical: Authority Impersonation, Coercive Isolation
>>> ALERT: CRITICAL  Risk: 77/100 | Phase: deep_path
    Verdict: High: Authority Impersonation, Coercive Isolation
```

**4b. Or use the Streamlit UI (terminal 2 instead)** — visual, file-based demo:

```bash
streamlit run ui/streamlit_app.py --server.headless true --server.port 8501
```

Open **http://localhost:8501**, upload your call recording (e.g. `demo_call.wav`),
click **Analyze call**, then expand:

* **Stage 1 – Acoustic & Diarization** – speech segments, urgency, spoof score
* **Stage 3 – Triage Details** – redacted PII, tactic scores, asymmetric rule
* **Stage 4 – Cognitive Explanation Card** – quotes, psychology, reality checks, steps
* **Raw JSON output** – exact `AnalyzerOutput` schema payload

> Tips:
> * Tick **Demo mode: use scripted scam transcript (no ASR)** in the sidebar to
>   inject the built-in digital-arrest utterances. This bypasses the ASR model and
>   guarantees a **CRITICAL / deep_path (risk 91)** result, which is the ideal
>   demo of the Stage 4 cognitive explanation card. Untick it to use the real ASR
>   model on the uploaded audio.
> * Leave **Run audio deepfake detector (Stage 1A)** on to see `deepfake_verdict`
>   / `deepfake_spoof_score` in the verdict box. The shipped checkpoint
>   `models/best_model_real.pth` is auto-discovered.

**5. What this proves:** VAD turn detection, Stage 3 risk scoring, escalation
across `τ = 0.70`, and delivery of a full cognitive explanation card.

### Demo B — With the Android APK (real-time phone)

Use this after Demo A works. The APK streams live mic audio to the **same**
WebSocket server from Demo A; the phone only renders alerts.

**1. Start the server on your PC** (terminal 1, same as Demo A step 3):

```bash
python src/realtime_server.py
```

Make sure the PC and phone are on the same Wi-Fi, and note the PC IP:

```bash
hostname -I     # Linux
ipconfig        # Windows
```

**2. Point the app at that IP** — edit `mobile_app/App.js`:

```js
// Android emulator:  ws://10.0.2.2:8000/ws/analyze
// Physical device:   ws://<YOUR-PC-IP>:8000/ws/analyze
const WS_URL = "ws://<YOUR-PC-IP>:8000/ws/analyze";
```

**3. Install Node dependencies:**

```bash
cd mobile_app
npm install
```

**4. Build and install the APK** (Android Studio + SDK + JDK 17 + device/emulator
required):

```bash
npx react-native start &          # Metro bundler, terminal 2
npx react-native run-android      # builds + installs app-debug.apk, terminal 3
```

APK-only build (no install):

```bash
cd android && ./gradlew assembleDebug
# APK: android/app/build/outputs/apk/debug/app-debug.apk
adb install android/app/build/outputs/apk/debug/app-debug.apk
```

If the checked-in Gradle skeleton fails to build, generate a fresh RN 0.73
project (`npx react-native init ScamAnalyzer --version 0.73.6`) and copy
`App.js`, `index.js`, `app.json`, `babel.config.js`, `metro.config.js`, and the
Android permissions from `mobile_app/` into it — see `mobile_app/SETUP_ANDROID.md`.

**5. First run on the phone:**

1. Launch the app → **Grant Microphone Permission** → Allow.
2. Tap **▶ Start Monitoring Call**.
3. Place the phone on speaker during a suspicious call (or play scam-call audio
   near the mic).
4. Watch for a **caution banner** (medium risk) or the full-screen **critical
   overlay** (tactics, bound quote, reality checks, verification steps, deepfake
   verdict).
5. Tap **I Understood — Dismiss Alert** to clear.

> Android/iOS block silent interception of regular cellular calls, so this app
> uses **speakerphone-assisted capture** with the user's consent. It does not
> upload audio anywhere: analysis happens on the PC/server in this demo.

### Train the deepfake detector

```bash
# Legacy synthetic integration fixture (not used as the default detector):
python src/deepfake/training.py --epochs 6 --samples-per-class 400

# Recommended: train on real corpora (see dataset section below):
python -m deepfake.train_real \
  --manifest data/multilingual/manifest.csv \
  --epochs 5 --out models/best_model_real.pth
```
The synthetic generator produces `best_model10.pth` for integration tests only;
the pipeline prefers `models/best_model_real.pth` when it is present.

### Model validation & limitations (Stage 1A)

Run the validation suite:

```bash
pytest tests/test_deepfake.py -q
```

**Shipped checkpoint:** `models/best_model_real.pth` (real corpora + telephone
channel augmentation). The synthetic `best_model10.pth` is kept only as a
legacy integration fixture; it scores real-world corpora poorly.

| Check | Result |
|-------|--------|
| Held-out synthetic real/fake (legacy fixture, `best_model10.pth`) | accuracy 1.000, precision 1.000, recall 1.000, F1 1.000 |
| Real phone voicemail (31 s local sample, not distributed), shipped model | `human`, spoof prob ≈ 0.10–0.28 (clean model falsely gave 0.945) |
| Real held-out corpus (933 clips), shipped model | EER 16.40% (see table below) |
| Pipeline integration | `deepfake_verdict` populated on both fast and deep paths |
| Test suite | `12 passed` |

### Real-world and multilingual datasets

The synthetic generator in `training.py` is only an integration demo. Real
training data is prepared with the scripts below.

| Corpus | Use | Language | Access |
|--------|-----|----------|--------|
| [ASVspoof 2019 LA](https://huggingface.co/datasets/Bisher/ASVspoof_2019_LA) | bonafide + spoof | English | open, 25k train / 25k dev / 71k eval |
| [IndicSynth](https://huggingface.co/datasets/vdivyasharma/IndicSynth) | spoofed speech | Hindi, Gujarati + 10 more | open (ACL 2025) |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) `hi_in`, `gu_in` | real speech | Hindi, Gujarati | open |
| [scam-nonscam-youtube-calls](https://huggingface.co/datasets/sumitkant/scam-nonscam-youtube-calls) | **real scam/non-scam phone audio** | English | open (~1.3 GB) |
| [TeleAntiFraud-28k](https://huggingface.co/datasets/JimmyMa99/TeleAntiFraud) | telecom fraud audio+text | Chinese | HF login required |
| [vishing_data](https://huggingface.co/datasets/BaekRok/vishing_data) | voice-phishing calls | English | open |
| [MLAAD](https://huggingface.co/datasets/mueller91/MLAAD) | 50+ language spoofs | multilingual | HF login, CC BY-NC (no commercial use) |

```bash
# 1. Balanced ASVspoof 2019 LA subset (1000/class train, 300/class dev/test)
python -m deepfake.real_dataset --out data/asvspoof2019

# 2. Add Hindi/Gujarati spoof (IndicSynth) + real (FLEURS) + real scam calls.
#    To skip re-downloading IndicSynth, place cached hindi.parquet / gujarati.parquet
#    in data/cache/indic_parquet/ (or pass --indic-parquet-dir <dir>).
python -m deepfake.multilingual_dataset \
    --out data/multilingual --per-lang 600 --scam-per-class 200

# 3. Train on real data and report EER overall and per language
python -m deepfake.train_real \
    --manifest data/multilingual/manifest.csv \
    --epochs 5 --out models/best_model_real.pth
```

The acoustic detector itself is language-agnostic (spectral artifacts, not
words), but language balance in training is still required to avoid a
language shortcut. Stage 2 ASR is separately set with `--asr-language` /
`language="en-hi"`; Whisper tiny.en is English-only, so use `whisper-tiny`
(multilingual) or larger for Hindi/Gujarati transcripts.

**Built combined dataset:** 5,417 clips — ASVspoof 3,200 (en), IndicSynth 1,200
(hi/gu spoofs), FLEURS 671 (hi/gu real), real scam/non-scam calls 346 (en).

**Held-out test EER (933 clips, unseen speakers/attacks):**

| Checkpoint | Overall | English | Hindi | Gujarati | Notes |
|------------|---------|---------|-------|----------|-------|
| `best_model10.pth` (synthetic) | 39.23% | 39.27% | 53.06% | 76.79% | fails on real data |
| `best_model_real_clean.pth` (real, no augmentation) | **13.63%** | 18.26% | 0.00% | 0.00% | best benchmark EER |
| `best_model_real.pth` (real + channel augmentation) | 16.40% | 25.59% | 0.56% | 0.00% | **shipped default** — no false positive on a real Jio bank voicemail (0.276 → human, vs 0.945 → synthetic for the clean model) |

⚠️ The 0% Hindi/Gujarati EER is **source-confounded**: in those languages real
speech comes only from FLEURS and spoofs only from IndicSynth, so the model can
separate corpora rather than genuine spoof artifacts. Treat it as evidence of
coverage, not a clean language benchmark. English EER is the meaningful number:
the test split contains ASVspoof attacks A07–A19 never seen in training.

`--augment` adds telephone-channel augmentation (band-pass, noise, 8 kHz
round-trip) to reduce false positives on real phone audio:

```bash
python -m deepfake.train_real \
  --manifest data/multilingual/manifest.csv --augment \
  --epochs 5 --out models/best_model_real_aug.pth
```

To audit source shortcuts explicitly:

```bash
python -m deepfake.train_real \
  --manifest data/multilingual/manifest.csv \
  --epochs 3 --holdout-source ASVspoof2019 \
  --out models/best_model_holdout_asvspoof.pth
```

Measured leave-one-source-out EER: **39.50%** on ASVspoof when it is excluded
from training (vs 16.40% when included). This confirms that a meaningful part
of the current performance is source-specific. The model is a strong
demo/baseline, not a source-agnostic production detector.

#### Underfit / overfit and dataset-quality diagnosis

Controlled sweep (fixed unseen test set, 5 epochs, original generator):

| samples/class | train acc | val acc | unseen test acc |
|---------------|-----------|---------|-----------------|
| 25            | 1.000     | 0.400   | 0.500           |
| 50            | 1.000     | 0.500   | 0.510           |
| 100           | 1.000     | 1.000   | 1.000           |
| 200           | 1.000     | 1.000   | 1.000           |

* **Not underfit**: train loss falls 0.63 → 0.0005, train accuracy reaches 100%.
* **Overfits badly with little data**: 25–50/class gives chance-level validation
  and test accuracy while training accuracy is 100% (11.7 M parameters).
* **The dataset is too easy**: a depth-2 decision tree on *spectral centroid
  alone* reaches 100% 5-fold CV accuracy. Fakes were generated with a strong
  metallic AM (12–28 Hz), different f0 range and extra high-frequency energy
  that real clips lacked — the model learned that one cue, not "fake speech".
* **Shortcut learning proven by ablation**: when the metallic cue is removed and
  f0/noise/second formant are matched to real speech, the detector finds
  **0/30** fakes. Telephony 3.4 kHz low-pass → 8/30. Quiet audio (×0.2) → 0/30
  (fixed by peak normalization; see below).

Applied fixes: peak-level normalization in preprocessing (gain invariance),
channel/level augmentation in training (time shift, gain, 10–30 dB noise,
3.4 kHz low-pass, 8 kHz round-trip), and a mixed "obvious + hard" fake generator.
The checkpoint was retrained with these changes.

**Bottom line:** more of the *same* synthetic data will not help — accuracy
saturated at 100/class. Useful progress needs real spoof corpora (ASVspoof
2019/2021, Orpheus, WaveFake) plus channel/codec augmentation. The 95–97%
figure quoted elsewhere refers to the upstream `fraud-audio-detection` project,
not this checkpoint.

**Inference requirements**
* Inputs are peak-normalized to 0.9, matching training (otherwise quiet fakes
  are misclassified as human).
* Waveform length is padded to 4 s. Inputs shorter than 4 s are **tiled**
  (repeated) rather than zero-padded, because zero padding destroys the spectral
  pattern and makes cloned voices look human.
* The model receives the **raw dB Mel spectrogram** used in training — no
  ImageNet mean/std normalization.

### Real ASR model

Stage 2 auto-downloads a sherpa-onnx Whisper Tiny model to `models/asr/`. If the
download or `sherpa-onnx` is unavailable, it falls back to `faster-whisper` (which
auto-downloads from Hugging Face), then to the demo stub.

## Real-Time Preventive Mode (live call monitoring)

The system can monitor an **ongoing call in real time** and alert the victim
*before* they send money or share an OTP. It uses a streaming ring buffer +
VAD turn detection: each completed caller utterance is run through the
four-stage funnel (ASR → PII excision → semantic triage → SLM explainer), and
alerts are pushed instantly.

### Run the real-time WebSocket server

```bash
pip install -e .            # fastapi / uvicorn / websockets already declared
python src/realtime_server.py
# Server listens on ws://0.0.0.0:8000/ws/analyze by default.
# Override with SCAM_ANALYZER_HOST / SCAM_ANALYZER_PORT if needed.
```

Or with Docker (machine-independent, zero local Python/ffmpeg setup):

```bash
cd docker
docker compose up --build                # realtime API + WebSocket server (port 8000)
docker compose --profile ui up --build   # server (8000) + Streamlit UI (8501)
docker compose run --rm scam-analyzer pytest -v  # run test suite inside container
```

### Mobile app (React Native)

Complete app in `mobile_app/`:

| File | Purpose |
|------|---------|
| `mobile_app/App.js` | Permission handling, WebSocket audio streaming, server URL & demo toggle, real-time alert UI (caution banner + critical overlay) |
| `mobile_app/package.json` | Dependencies (`react-native-audio-record`, `react-native-permissions`, `buffer`) |
| `mobile_app/android/app/src/main/AndroidManifest.xml` | Android permissions (`RECORD_AUDIO`, `INTERNET`, `FOREGROUND_SERVICE`, etc.) |
| `mobile_app/ios/scam_analyzer/Info.plist` | iOS usage descriptions (Microphone, Speech Recognition, background audio) |

**Setup flow:**
1. Install: `cd mobile_app && npm install`
2. Launch (`npx react-native run-android` or `run-ios`) — or configure `DEFAULT_WS_URL` in `App.js` / edit the server URL directly in the app UI (`ws://10.0.2.2:8000/ws/analyze` for Android emulator, `ws://<YOUR-PC-IP>:8000/ws/analyze` for physical phone).
3. Run: `npx react-native run-android` or `run-ios`
4. On first launch, grant **Microphone** permission (asked during setup).
5. Tap **Start Monitoring Call**, place the phone on speaker during the call.
6. The app streams 16 kHz PCM chunks to the server; each caller turn is analyzed.
   * **Caution banner** (medium risk, fast path) — non-intrusive, verify before acting.
   * **Critical full-screen overlay** (high risk, deep path) — full cognitive explanation card, reality checks, and verification steps.

### How real-time prevention works

```
Live mic audio → 16 kHz PCM chunks → WebSocket → Streaming pipeline
                                                │
                                                ▼
                              VAD turn detection (silence ≥ 600 ms ends a turn)
                                                │
                                                ▼
                              ASR → PII excision → semantic triage (Stage 3)
                                                │
                  risk < 0.30 ─────────────────┼────────────── risk ≥ 0.70
                  (benign)                     │              (escalate → Stage 4)
                                                ▼              ▼
                                      Caution banner    Cognitive explainer
                                      (fast path)         → Critical alert overlay
```

The key preventive property: **Stage 3 runs on every caller turn in ~5–35 ms**, so a caution banner appears within milliseconds of a suspicious utterance, and the deep-path cognitive card fires before the victim is asked for money/OTP — breaking the attacker's "amygdala hijack."

### Mobile OS reality (permissions you must ask at setup)

* **Android:** `RECORD_AUDIO`, `INTERNET`, `FOREGROUND_SERVICE_MICROPHONE`, `POST_NOTIFICATIONS`. Silent background interception of standard cellular PSTN calls is blocked by the OS; the app uses speakerphone-assisted capture (user places phone on speaker during the call).
* **iOS:** `NSMicrophoneUsageDescription`, `NSSpeechRecognitionUsageDescription`, background audio mode. Same constraint — speakerphone-assisted live capture, or post-call Share Extension ingestion.

## Running tests

```bash
pip install -e ".[dev]"
pytest
```

## Android / iOS native wrappers

Platform-native ingestion adapters live in `native/`:

* `native/android/` — Kotlin: `FileObserver` post-call watcher,
  `CallScreeningService` telecom companion, `AccessibilityService` speakerphone
  loopback, foreground pipeline service, `AndroidManifest.xml`.
* `native/ios/` — Swift: Share Extension (Voice Memos/Notes, App Group),
  `SFSpeechRecognizer`/`SpeechDetector` speakerphone loopback, CallKit VoIP
  interception.

See `native/NATIVE_INTEGRATION.md` for the full wiring guide (architecture design
notes, section 1).

## Mobile deployment (production)

The architecture targets Android 10–16 and iOS 18–26 via compliant ingestion adapters:

* **Android:** `FileObserver` + `READ_MEDIA_AUDIO` (post-call OEM dialer recordings),
  `CallScreeningService` / `InCallService` (telecom companion), `AccessibilityService`
  + `VOICE_RECOGNITION` with Speakerphone Acoustic Loopback fallback.
* **iOS:** Voice Memos / Notes Share Extension + App Group (post-call transcript),
  Speakerphone + `SpeechDetector` (iOS 26) / `SFSpeechRecognizer`, `CallKit` + WebRTC
  (VoIP).

A single **Rust core inference engine** (Stage 1–4 orchestration, DSP, PII redaction,
ONNX Runtime, llama.cpp/ExecuTorch bindings) is bridged to Flutter (`flutter_rust_bridge`)
or native SwiftUI/Jetpack Compose (`UniFFI` / C FFI), following the **Two-Phase
Sequential Memory Lifecycle** (ASR buffers unloaded before SLM activation; SLM weights
mmap'd read-only) to stay within 272 MB – 2,330 MB active RAM across 4 GB / 6 GB /
8 GB+ device tiers.

Hardware-tier model selection (architecture design notes, §4):

| Tier | Device RAM | Stage 4 SLM | Example devices |
|------|-----------|-------------|-----------------|
| 1 | 4 GB | Gemma 3 1B / Qwen3 0.6B (4-bit) | iPhone SE 3, older Android |
| 2 | 6 GB | Llama 3.2 1B / Qwen3 1.7B (4-bit) | iPhone 14/15, Pixel 9, mid-range Android |
| 3 | 8–16 GB | Phi-4 Mini 3.8B / Llama 3.2 3B (4-bit) or OS Gemini Nano | iPhone 15 Pro–17 Pro, Galaxy S24/S25, Pixel 9/10 Pro |

## Integration with fraud-audio-detection

The audio deepfake detector (`src/deepfake/`) is taken directly from
[mlvanguards/fraud-audio-detection](https://github.com/mlvanguards/fraud-audio-detection):
`CRNNWithAttn` (ResNet18 + Bi-GRU + attention pooling) with Mel-spectrogram
preprocessing and time-shift / noise / pitch / gain augmentation.

The default checkpoint `models/best_model_real.pth` is trained on the real
multilingual manifest in this repository. To use legacy/upstream weights:

1. Train or obtain `best_model10.pth` and place it in `models/`.
2. Set `deepfake_checkpoint: "models/best_model10.pth"` in `config.yaml`, or pass
   it to `ScamAnalyzerPipeline(deepfake_checkpoint=...)`.

## Output schema (Stage 4)

The explainer emits deterministic JSON matching `schema.AnalyzerOutput`:

```json
{
  "overall_risk_score": 96,
  "threat_verdict": "Critical: Authority Impersonation & Coercive Isolation (Digital Arrest Pattern)",
  "tactics_detected": [
    {
      "tactic": "Authority Impersonation",
      "confidence": 0.98,
      "timestamp": "00:14 - 00:42",
      "exact_quote": "This is Inspector Sharma from Mumbai Cyber Crime...",
      "psychological_explanation": "The caller is invoking ..."
    }
  ],
  "deepfake_spoof_score": 0.91,
  "deepfake_verdict": "synthetic",
  "reality_check_facts": ["Indian law enforcement NEVER conducts arrests over WhatsApp/Skype..."],
  "recommended_verification_steps": ["Hang up immediately...", "Report on cybercrime.gov.in or dial 1930."],
  "escalation_threshold_crossed": true,
  "phase": "deep_path"
}
```

A `GBNF_GRAMMAR` string in `schema.py` constrains SLM decoding to this flat, non-recursive
schema (llama.cpp / XGrammar).

## Feasibility

**Yes — feasible and implementable.** The three inputs are complementary rather than
overlapping:

| Source | Role in integrated system |
|--------|---------------------------|
| `fraud-audio-detection` (GitHub) | Stage 1A audio deepfake spoof score (is the voice synthetic?) |
| Cognitive design notes | Taxonomy, asymmetric action rule, exact JSON schema, LLM system prompt |
| Architecture design notes | Four-stage mobile pipeline, Stage 1–4 model fleet, OS ingestion adapters, memory tiers |

The deepfake model catches AI voice-cloning scams; the triage + explainer catch live-human
social engineering (CBI/RBI impersonation, OTP extraction, digital arrest). Used together
they give defense-in-depth. The raw multiplicative veto (`P(synthetic) × P(scam)`) is
**avoided** because real-human scammers would score ~0 on synthetic detection.

## Repository hygiene

This repository is intentionally small enough to clone and push:

* `data/` (multi-GB corpora, manifests, cached parquet shards) is **gitignored**.
  Regenerate it with the dataset scripts above.
* Only the default `models/best_model_real.pth` is committed (≈45 MB, below
  GitHub's 100 MB per-file limit). Other checkpoints and downloaded ASR models
  are gitignored.
* Personal call recordings and videos are gitignored — do not commit real calls.
* Signed/temporary Hugging Face URLs are never stored.
* Set `FFMPEG_BIN` if `ffmpeg` is not on `PATH` (needed for MP4/M4A uploads).

## License

MIT. See `LICENSE` (inherited from the integrated fraud-audio-detection code where
applicable) and the new project code.
