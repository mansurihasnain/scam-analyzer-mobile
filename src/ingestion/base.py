"""
Base class for mobile OS audio / transcript ingestion adapters.

Architecture design notes section 1: Mobile OS anti-wiretapping sandboxes block third-party
apps from directly tapping cellular PSTN audio. Ingestion must be decoupled from the
core inference engine and support three acquisition modes:
  - Post-Call File or Transcript Ingestion
  - Live In-Call Companion or VoIP Interception
  - Speakerphone Acoustic Loopback
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class IngestedAudio:
    samples: "np.ndarray"  # 16 kHz mono PCM float32
    sample_rate: int
    source: str  # "oem_dialer", "voip", "speakerphone", "share_extension", ...
    mode: str  # "post_call" | "live_call" | "voip"
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    metadata: dict = None

    def __post_init__(self):
        import numpy as np
        if self.metadata is None:
            self.metadata = {}


class IngestionAdapter(ABC):
    """Platform-specific audio ingestion. Subclasses implement OS hooks."""

    def __init__(self, platform: str):
        self.platform = platform  # "android" | "ios"

    @abstractmethod
    def is_available(self) -> bool:
        """Whether this ingestion path is available on the current device/OS."""

    @abstractmethod
    def request_permissions(self) -> bool:
        """Request OS permissions; return True if granted."""

    @abstractmethod
    def ingest(self) -> Optional[IngestedAudio]:
        """Pull the next available audio/transcript for analysis."""


class NullAdapter(IngestionAdapter):
    """Fallback adapter for environments without mobile OS APIs (desktop/demo)."""

    def __init__(self):
        super().__init__("desktop")

    def is_available(self) -> bool:
        return True

    def request_permissions(self) -> bool:
        return True

    def ingest(self) -> Optional[IngestedAudio]:
        return None
