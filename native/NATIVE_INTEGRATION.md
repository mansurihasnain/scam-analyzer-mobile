# Native Mobile Integration (Android + iOS)

This directory contains the platform-native ingestion wrappers that connect the
OS audio/transcript capture layer to the Python/Rust inference core
(`src/pipeline.py`), per architecture design notes section 1.

## Android — `native/android/`

| File | Purpose |
|------|---------|
| `ScamAnalyzerIngestion.kt` | Three compliant ingestion pathways (architecture design notes §1.1) |
| `ScamAnalyzerPipelineService.kt` | Foreground service owning pipeline lifecycle |
| `ScamAnalyzerResult.kt` | Result data model passed back to the UI |
| `AndroidManifest.xml` | Required permissions & service declarations |

### Android ingestion pathways implemented

1. **Post-Call File Watcher** (`CallRecordingFileObserver`) — monitors OEM dialer
   recording folders (`READ_MEDIA_AUDIO` + `READ_CALL_LOG` + `READ_PHONE_STATE`),
   fully Play Store policy compliant.
2. **Telecom Companion** (`ScamCallScreeningService` / `CallScreeningService`) —
   inspects incoming/outgoing calls via `onScreenCall(Call.Details)`, checks
   `getCallerNumberVerificationStatus()` before the phone rings
   (`BIND_TELECOM_CONNECTION_SERVICE`).
3. **Live Capture** (`ScamAccessibilityService` + `MediaRecorder` MIC source) —
   speakerphone acoustic loopback at 16 kHz mono PCM when `VOICE_RECOGNITION` is
   restricted by the OEM (`BIND_ACCESSIBILITY_SERVICE` + `RECORD_AUDIO`).

### Wiring to the Python core

The Kotlin service invokes the analysis pipeline via one of:
- **Chaquopy** (embedded CPython) — call `src/pipeline.py` `ScamAnalyzerPipeline`
  directly from Kotlin.
- **gRPC / WebSocket** to a local Rust core (the production recommendation:
  unified Rust engine bridged via `flutter_rust_bridge` or `UniFFI`).

```kotlin
// Example: start the post-call watcher from your Activity
ScamAnalyzerIngestion.startCallRecordingWatcher(
    context = this,
    watchDir = File(Environment.getExternalStorageDirectory(), "Recordings")
) { uri ->
    val intent = Intent(this, ScamAnalyzerPipelineService::class.java).setData(uri)
    startForegroundService(intent)
}
```

## iOS — `native/ios/`

| File | Purpose |
|------|---------|
| `ScamAnalyzerIngestion.swift` | Share Extension, SpeechDetector/SFSpeechRecognizer, CallKit |
| `ScamAnalyzerShareExtension.swift` | Share Extension entry point (Voice Memos/Notes) |

### iOS ingestion pathways implemented (architecture design notes §1.2)

1. **Share Extension** (`ScamAnalyzerShareExtension`) — reads shared transcripts /
   audio from the App Group container (Voice Memos / Notes, iOS 18.1+); runs the
   pipeline locally with no microphone permission in the host app.
2. **Speakerphone Loopback** (`startSpeakerphoneTranscription`) — `SFSpeechRecognizer`
   (iOS 13–25) or `SpeechDetector` (iOS 26) over the microphone when the user
   places the phone on speaker during a suspicious call.
3. **CallKit VoIP** (`handleVoIPAudioStream`) — tees app-managed VoIP audio
   (`PushKit` + `CXProviderDelegate`, `AVAudioSession .voiceChat`) into the
   analysis buffer. Note: CallKit is unavailable on the China mainland App Store.

### Wiring to the Python core

Set `ScamAnalyzerIngestion.shared.onAnalysisResult` in your app delegate and
implement `runPipeline(samples:transcript:)` to call your local engine (PythonKit
embedded CPython, or gRPC/WebSocket to a Rust core).

```swift
ScamAnalyzerIngestion.shared.onAnalysisResult = { result in
    // Render the Cognitive Explanation Card (Stage 4 output)
    showVerdict(result.threatVerdict, risk: result.overallRiskScore)
}
```

## Cross-Platform Core Recommendation

For a single maintainable codebase, implement Stages 1–4 in **Rust** (ONNX
Runtime / sherpa-onnx / llama.cpp or ExecuTorch) and bridge to the UI:
- **Flutter** → `flutter_rust_bridge`
- **Native** → Mozilla `UniFFI` / C FFI

This keeps active RAM within the Phase-1 budget (272–687 MB) and the Phase-2
SLM budget (880–2,330 MB) across 4 GB / 6 GB / 8 GB+ device tiers
(architecture design notes §4–5).

## Required permissions summary

| Platform | Permission | Purpose |
|----------|-----------|---------|
| Android | `READ_MEDIA_AUDIO` | Read OEM dialer call recordings |
| Android | `RECORD_AUDIO` | Speakerphone loopback capture |
| Android | `BIND_ACCESSIBILITY_SERVICE` | AccessibilityService live capture |
| Android | `BIND_TELECOM_CONNECTION_SERVICE` | Call screening companion |
| iOS | Microphone | Speakerphone transcription |
| iOS | Speech Recognition | SFSpeechRecognizer / SpeechDetector |
| iOS | CallKit | VoIP call interception |
| iOS | App Group | Share Extension container access |
