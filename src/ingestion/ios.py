"""
iOS ingestion adapters (Architecture design notes section 1.2).

Three compliant pathways for iOS 18-26:
  1. Native Call Recording & Transcript Share Extension (Voice Memos / Notes, App Group)
  2. Speakerphone Acoustic Loopback (SpeechDetector iOS 26 / SFSpeechRecognizer)
  3. VoIP & Enterprise Line Integration (CallKit + WebRTC)

iOS sandbox isolates cellular baseband audio; third-party apps cannot record standard
PSTN calls in the background.
"""

from __future__ import annotations

from .base import IngestedAudio, IngestionAdapter


class IosShareExtensionAdapter(IngestionAdapter):
    """Post-call / mid-call transcript via Voice Memos/Notes Share Extension + App Group."""

    def __init__(self, app_group_id: str):
        super().__init__("ios")
        self.app_group_id = app_group_id

    def is_available(self) -> bool:
        return True

    def request_permissions(self) -> bool:
        return True

    def ingest(self):
        return None


class IosSpeakerphoneAdapter(IngestionAdapter):
    """Live speakerphone capture via SpeechDetector (iOS 26) / SFSpeechRecognizer fallback."""

    def __init__(self):
        super().__init__("ios")

    def is_available(self) -> bool:
        return True

    def request_permissions(self) -> bool:
        return True

    def ingest(self):
        return None


class IosCallKitAdapter(IngestionAdapter):
    """VoIP call interception via CallKit (CXProviderDelegate) + AVAudioSession .voiceChat."""

    def __init__(self):
        super().__init__("ios")

    def is_available(self) -> bool:
        return True

    def request_permissions(self) -> bool:
        return True

    def ingest(self):
        return None


def get_ios_adapters() -> list:
    return [
        IosShareExtensionAdapter(app_group_id="group.com.scamanalyzer"),
        IosSpeakerphoneAdapter(),
        IosCallKitAdapter(),
    ]
