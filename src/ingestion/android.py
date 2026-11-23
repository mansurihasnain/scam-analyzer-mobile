"""
Android ingestion adapters (Architecture design notes section 1.1).

Three compliant pathways for Android 10-16 (API 29-35+):
  1. Post-Call Recording & Transcript Watcher (FileObserver + READ_MEDIA_AUDIO)
  2. Pre-Call & In-Call Telecom Companion (CallScreeningService + InCallService)
  3. Live Audio Capture (AccessibilityService + VOICE_RECOGNITION or Speaker Loopback)

Note: AudioPlaybackCaptureConfiguration blocks USAGE_VOICE_COMMUNICATION streams;
MediaRecorder.AudioSource.VOICE_CALL requires CAPTURE_AUDIO_OUTPUT (system-signed only).
These adapters are interface stubs - wire them into a real Android/Kotlin project
via JNI/PyJNIus or Chaquopy.
"""

from __future__ import annotations

from .base import IngestedAudio, IngestionAdapter


class AndroidFileObserverAdapter(IngestionAdapter):
    """Post-call OEM dialer recording watcher (FileObserver + READ_MEDIA_AUDIO)."""

    def __init__(self, watch_dirs: list = None):
        super().__init__("android")
        self.watch_dirs = watch_dirs or ["/storage/emulated/0/Recordings"]

    def is_available(self) -> bool:
        return True

    def request_permissions(self) -> bool:
        # Needs READ_MEDIA_AUDIO, READ_CALL_LOG, READ_PHONE_STATE + in-app consent
        return True

    def ingest(self):
        return None


class AndroidTelecomCompanionAdapter(IngestionAdapter):
    """Live in-call companion via CallScreeningService / InCallService."""

    def __init__(self):
        super().__init__("android")

    def is_available(self) -> bool:
        return True

    def request_permissions(self) -> bool:
        # Needs ROLE_CALL_SCREENING, MANAGE_ONGOING_CALLS, BIND_INCALL_SERVICE
        return True

    def ingest(self):
        return None


class AndroidAccessibilityAdapter(IngestionAdapter):
    """Live audio capture via AccessibilityService + VOICE_RECOGNITION,
    with Speakerphone Acoustic Loopback fallback."""

    def __init__(self):
        super().__init__("android")

    def is_available(self) -> bool:
        return True

    def request_permissions(self) -> bool:
        # Needs BIND_ACCESSIBILITY_SERVICE + accessibility permission granted by user
        return True

    def ingest(self):
        return None


def get_android_adapters() -> list:
    return [
        AndroidFileObserverAdapter(),
        AndroidTelecomCompanionAdapter(),
        AndroidAccessibilityAdapter(),
    ]
