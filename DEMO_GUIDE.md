# Scam Analyzer Mobile — Step-by-Step Demo Guide

This guide walks you through a complete, working demonstration of real-time
preventive social-engineering detection:

1. Start the Python inference server (WebSocket)
2. Stream synthetic scam-call audio into it (demo client)
3. Observe real-time alerts (caution banner + critical overlay)
4. Set up and run the Android app end-to-end

---

## Prerequisites

| Tool | Version | Install check |
|------|---------|---------------|
| Python | 3.11+ | `python3 --version` |
| pip | bundled | `pip --version` |
| Node.js | 18+ | `node --version` |
| React Native CLI | — | `npx react-native --version` (use `npx`, no global install) |
| Android Studio | latest | with Android SDK, emulator or physical device |

---

## Step 0 — Open the project

```bash
cd scam-analyzer-mobile
```

All paths below are relative to this folder.

---

## Step 1 — Create & activate the Python virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate
```

---

## Step 2 — Install Python dependencies

```bash
pip install --upgrade pip
pip install -e .        # includes fastapi, uvicorn, websockets
```

This installs torch, torchaudio, faster-whisper, streamlit, onnxruntime,
scikit-learn, pydantic, librosa, soundfile, etc.

---

## Step 3 — Deepfake detector checkpoint (Stage 1A)

The repository already ships `models/best_model_real.pth`, trained on real
corpora with telephone-channel augmentation. The pipeline auto-discovers it at
startup, so the deepfake spoof score is computed during live analysis — **no
training is required for the demo**.

To regenerate the legacy synthetic *integration fixture* (`best_model10.pth`):

```bash
python src/deepfake/training.py --epochs 6 --samples-per-class 300
```

To retrain the shipped real-data detector, follow the dataset/training commands
in `README.md`.

---

## Step 4 — Start the real-time WebSocket server

This is the inference backend the mobile app (or demo client) talks to.

```bash
python src/realtime_server.py
```

Expected output:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     WebSocket /ws/analyze connected
```

The server listens on `ws://0.0.0.0:8000/ws/analyze`.

> **Docker alternative:** `cd docker && docker compose up`

Keep this terminal open. Open a second terminal for the demo client.

---

## Step 5 — Run the streaming demo (no Android needed yet)

This generates synthetic scam-call audio (2 turns: authority impersonation +
financial extraction), streams it in 200 ms chunks over WebSocket, and prints
every alert the server pushes back.

```bash
python src/demo_stream.py
```

### Expected output

```
[demo] streaming 3.0s of synthetic scam call audio
[demo] connecting to ws://localhost:8000/ws/analyze ...

>>> ALERT: CAUTION
    Risk: 33/100 | Phase: fast_path
    Verdict: Medium: Benign
    Tactic: Authority Impersonation (0.51)
      Quote: [CALLER_1]: This is Inspector Sharma from Mumbai Cyber Crime...
      Explanation: The caller is invoking the name of a law-enforcement...

>>> ALERT: CRITICAL
    Risk: 91/100 | Phase: deep_path
    Verdict: Critical: Authority Impersonation, Coercive Isolation
    Tactic: Authority Impersonation (0.99)
      Quote: [CALLER_1]: This is Inspector Sharma from Mumbai Cyber Crime...
      Explanation: The caller is invoking the name of a law-enforcement...
    Tactic: Coercive Isolation (0.85)
      Quote: [USER]: This is under the Official Secrets Act...
      Explanation: The caller is cutting you off from family...
    Reality check: Indian law enforcement NEVER conducts interrogations over WhatsApp/Skype...
    Step: Hang up immediately—do not ask the caller for permission to disconnect.
```

This proves:
- **Turn detection** works (2 separate VAD turns detected)
- **Stage 3 triage** scores risk per turn (33 → 91)
- **Escalation** crosses τ = 0.70 → Stage 4 deep path fires
- **Preventive alert** arrives *during* the call, before any money is sent

---

## Step 6 — Android app setup (React Native)

### 6a. Install Node dependencies

```bash
cd mobile_app
npm install
```

This installs:
- `@react-native-voice/voice` — speech recognition (iOS/Android)
- `react-native-audio-record` — PCM mic capture
- `react-native-ws` — WebSocket client
- `react-native-permissions` — runtime permission dialogs

### 6b. Point the app at your server

Edit `mobile_app/App.js` and change `WS_URL` to your computer's IP:

```js
// Android emulator:  ws://10.0.2.2:8000/ws/analyze
// Physical device:   ws://<YOUR-PC-IP>:8000/ws/analyze
const WS_URL = "ws://<YOUR-PC-IP>:8000/ws/analyze";
```

Find your PC IP with `hostname -I` (Linux/Mac) or `ipconfig` (Windows).

### 6c. Android project setup

Ensure you have:
- Android Studio installed with SDK tools
- `ANDROID_HOME` / `ANDROID_SDK_ROOT` environment variable set
- An emulator running (API 21+) or a physical Android device with USB debugging enabled

The Android manifest already declares all required permissions
(`mobile_app/android/app/src/main/AndroidManifest.xml`):

```xml
<uses-permission android:name="android.permission.RECORD_AUDIO" />
<uses-permission android:name="android.permission.INTERNET" />
<uses-permission android:name="android.permission.ACCESS_NETWORK_STATE" />
<uses-permission android:name="android.permission.FOREGROUND_SERVICE" />
<uses-permission android:name="android.permission.FOREGROUND_SERVICE_MICROPHONE" />
<uses-permission android:name="android.permission.POST_NOTIFICATIONS" />
<uses-permission android:name="android.permission.READ_MEDIA_AUDIO" />
<uses-permission android:name="android.permission.READ_CALL_LOG" />
<uses-permission android:name="android.permission.READ_PHONE_STATE" />
```

### 6d. Run the app

```bash
cd mobile_app
npx react-native run-android
```

This compiles and installs the APK on your emulator/device.

### 6e. First-run flow on the device

1. **App launches** → shows "Microphone permission required" card.
2. Tap **"Grant Microphone Permission"** → Android system dialog appears → tap **Allow**.
3. Status changes to "Permissions granted. Tap Start to monitor call."
4. Tap **▶ Start Monitoring Call** → status: "Listening to call…"
5. **Place the phone on speaker** during a suspicious call (or play scam-call audio
   near the mic for testing).
6. The app streams 16 kHz PCM chunks to your Python server.
7. **Alerts appear in real time:**
   - **Caution banner** (orange, medium risk) — "Risk 55/100 — verify before sharing any OTP or money."
   - **Critical full-screen overlay** (red, high risk) — full cognitive explanation card with:
     - Tactics detected (Authority Impersonation, Coercive Isolation, etc.)
     - Bound quote from the caller
     - Psychological explanation in second-person plain language
     - Reality-check facts (e.g., "Indian law enforcement NEVER conducts arrests over WhatsApp/Skype")
     - Verification steps (e.g., "Hang up immediately… Report on cybercrime.gov.in or dial 1930")
     - Deepfake verdict if voice cloning detected
8. Tap **"I Understood — Dismiss Alert"** to clear.

---

## Step 7 — End-to-end demo scenario (without a real scam call)

If you don't have a live scam call handy:

1. Start the WebSocket server (Step 4).
2. Run `python src/demo_stream.py` (Step 5) to verify the backend.
3. For the Android app, play a recorded scam-call audio file near the phone's
   speaker/mic while monitoring is active, or stream audio from your PC to the
   phone's speaker and let the phone's mic pick it up.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: faster-whisper` | `pip install faster-whisper` |
| WebSocket connection refused | Confirm server is running; check `WS_URL` IP in `App.js`; ensure both devices are on the same Wi-Fi |
| Android build fails | Run `npx react-native run-android --verbose`; ensure Android SDK is installed and emulator/device is online |
| Mic permission not requested | Android API 33+ requires `POST_NOTIFICATIONS`; ensure you tap **Allow** on the system dialog |
| No alerts during streaming | Verify the audio contains voiced speech (not pure silence); check server logs for "real model returned empty text; using demo stub" |

---

## Architecture recap (why this is preventive)

```
Live mic → PCM chunks → WebSocket → Streaming pipeline
                                            │
                                            ▼
                              VAD turn end (silence ≥ 600 ms)
                                            │
                                            ▼
                              ASR → PII excision → semantic triage (5–35 ms)
                                            │
              risk < 0.30 ──────────────────┼────────────── risk ≥ 0.70
              (benign)                      │              (escalate → Stage 4)
                                            ▼              ▼
                                      Caution banner   Cognitive explainer → Critical overlay
                                      (fast path)      → Critical alert overlay
```

Stage 3 runs on **every** caller turn, so a caution banner appears within
milliseconds of a suspicious utterance, and the deep-path cognitive card fires
**before** the victim is asked for money or an OTP — breaking the attacker's
"amygdala hijack" in real time.

---

## Files created for this demo

| File | Purpose |
|------|---------|
| `src/streaming.py` | Streaming pipeline + VAD turn detector + per-turn analysis |
| `src/realtime_server.py` | FastAPI WebSocket server (receives audio, pushes alerts) |
| `src/demo_stream.py` | Synthetic scam-call audio generator + streaming test client |
| `mobile_app/App.js` | React Native app: permissions, WebSocket stream, alert UI |
| `mobile_app/package.json` | App dependencies |
| `mobile_app/android/app/src/main/AndroidManifest.xml` | Android permissions |
| `mobile_app/ios/scam_analyzer/Info.plist` | iOS usage descriptions |
| `docker/docker-compose.yml` | Server container deployment |
| `models/best_model10.pth` | Trained deepfake detector (from Step 3) |
