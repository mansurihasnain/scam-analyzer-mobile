"""
Shared utilities: deterministic PII redaction (MaskFlow-style), Aho-Corasick
lexical scanner, prosody extraction, temperature scaling, and the asymmetric
action rule (cognitive design notes §5).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Deterministic PII excision (MaskFlow-style checksum validators)
# ---------------------------------------------------------------------------


@dataclass
class PIIMatch:
    entity_type: str
    placeholder: str
    start: int
    end: int
    original: str


def _verhoeff_check(num: str) -> bool:
    """Verhoeff checksum for Aadhaar (12-digit)."""
    d = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
        [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
        [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
        [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
        [5, 9, 8, 7, 6, 0, 1, 2, 3, 4],
        [6, 5, 9, 8, 7, 1, 0, 2, 3, 4],
        [7, 6, 5, 9, 8, 2, 1, 0, 3, 4],
        [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
        [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
    ]
    p = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
        [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
        [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
        [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
        [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
        [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
        [7, 0, 4, 6, 1, 3, 5, 2, 9, 8],
    ]
    inv = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]
    c = 0
    for i, digit in enumerate(reversed(num)):
        c = d[c][p[i % 8][int(digit)]]
    return inv[c] == 0


def _luhn_check(num: str) -> bool:
    total = 0
    reverse = num[::-1]
    for i, ch in enumerate(reverse):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def redact_pii(text: str) -> Tuple[str, List[PIIMatch]]:
    """
    Deterministic PII redaction with mathematical checksum verification.
    Replaces sensitive spans with typed placeholders (<AADHAAR_1>, <UPI_VPA_1>, ...).
    """
    matches: List[PIIMatch] = []
    counters: Dict[str, int] = {}

    def alloc(entity: str) -> str:
        counters[entity] = counters.get(entity, 0) + 1
        return f"<{entity}_{counters[entity]}>"

    # Aadhaar: 12 digits (optionally space-separated 4-4-4)
    aadhaar_re = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
    for m in aadhaar_re.finditer(text):
        raw = m.group(0).replace(" ", "")
        if len(raw) == 12 and _verhoeff_check(raw):
            matches.append(
                PIIMatch("AADHAAR", alloc("AADHAAR"), m.start(), m.end(), m.group(0))
            )

    # PAN: 10 chars (5 alpha, 4 digit, 1 alpha)
    pan_re = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
    for m in pan_re.finditer(text):
        matches.append(
            PIIMatch("PAN", alloc("PAN"), m.start(), m.end(), m.group(0))
        )

    # UPI VPA: handle@psp
    upi_re = re.compile(r"\b[\w.\-]{2,}@[\w.\-]{2,}\b")
    for m in upi_re.finditer(text):
        matches.append(
            PIIMatch("UPI_VPA", alloc("UPI_VPA"), m.start(), m.end(), m.group(0))
        )

    # Credit card (Luhn): 13-19 digits
    cc_re = re.compile(r"\b\d{13,19}\b")
    for m in cc_re.finditer(text):
        raw = m.group(0)
        if _luhn_check(raw):
            matches.append(
                PIIMatch("BANK_ACCT", alloc("BANK_ACCT"), m.start(), m.end(), raw)
            )

    # Indian mobile: 10 digits
    mobile_re = re.compile(r"\b(?:\+91|0)?[6-9]\d{9}\b")
    for m in mobile_re.finditer(text):
        matches.append(
            PIIMatch("MOBILE", alloc("MOBILE"), m.start(), m.end(), m.group(0))
        )

    # Apply replacements right-to-left to preserve offsets
    result = text
    for m in sorted(matches, key=lambda x: x.start, reverse=True):
        result = result[: m.start] + m.placeholder + result[m.end :]
    return result, matches


# ---------------------------------------------------------------------------
# Aho-Corasick multi-pattern lexical scanner (Stage 3A)
# ---------------------------------------------------------------------------


class AhoCorasick:
    """Simple Aho-Corasick automaton for multi-pattern keyword matching."""

    def __init__(self, patterns: List[str]):
        self.patterns = patterns
        self._build()

    def _build(self) -> None:
        # Each node: dict of transitions, fail link, output list
        self.goto: List[Dict[str, int]] = [{}]
        self.fail: List[int] = [0]
        self.output: List[List[str]] = [[]]

        for pat in self.patterns:
            node = 0
            for ch in pat.lower():
                node = self.goto[node].setdefault(ch, len(self.goto))
                if node >= len(self.fail):
                    self.goto.append({})
                    self.fail.append(0)
                    self.output.append([])
            self.output[node].append(pat)

        # Build failure links (BFS)
        from collections import deque

        queue = deque()
        for ch, nxt in self.goto[0].items():
            queue.append(nxt)
            self.fail[nxt] = 0
        while queue:
            r = queue.popleft()
            for ch, nxt in self.goto[r].items():
                queue.append(nxt)
                f = self.fail[r]
                while f and ch not in self.goto[f]:
                    f = self.fail[f]
                self.fail[nxt] = self.goto[f].get(ch, 0)
                self.output[nxt].extend(self.output[self.fail[nxt]])

    def scan(self, text: str) -> List[str]:
        matched: List[str] = []
        node = 0
        for ch in text.lower():
            while node and ch not in self.goto[node]:
                node = self.fail[node]
            node = self.goto[node].get(ch, 0)
            if self.output[node]:
                matched.extend(self.output[node])
        return matched


SE_PATTERNS = [
    # Authority
    "digital arrest", "cbi", "rbi", "customs", "cyber crime", "cybercell",
    "police officer", "inspector", "warrant", "arrest", "fir", "section",
    "official secrets act", "supervision account", "forensic verification",
    # Urgency
    "within 2 hours", "immediate", "tonight", "do not disconnect",
    "account freeze", "suspended", "blocked",
    # Extraction
    "otp", "upi pin", "anydesk", "teamviewer", "rustdesk", "screen share",
    "remote access", "verification transfer", "safe account", "kyc",
    # Isolation
    "do not tell anyone", "stay on the call", "national security",
    "official secrets",
]


# ---------------------------------------------------------------------------
# Prosody / acoustic urgency features (Stage 1A DSP)
# ---------------------------------------------------------------------------


@dataclass
class ProsodyFeatures:
    speech_rate_wpm: float
    f0_pitch_variance: float
    interruption_overlap: float
    urgency_score: float  # 0.0–1.0


def extract_prosody(
    waveform: np.ndarray, sample_rate: int
) -> ProsodyFeatures:
    """
    Lightweight prosody extraction from raw 16 kHz mono PCM.
    Estimates speech rate (syllable nuclei proxy via energy envelope peaks)
    and F0 pitch variance (autocorrelation-based), plus a normalized urgency.
    """
    if len(waveform) == 0:
        return ProsodyFeatures(0.0, 0.0, 0.0, 0.0)

    # Energy envelope
    frame = max(1, sample_rate // 100)  # 10 ms frames
    energy = np.array(
        [
            np.sum(waveform[i : i + frame] ** 2)
            for i in range(0, len(waveform) - frame, frame)
        ]
    )
    if energy.size == 0:
        return ProsodyFeatures(0.0, 0.0, 0.0, 0.0)
    energy = energy / (energy.max() + 1e-9)

    # Speech rate proxy: count of energy peaks per minute
    threshold = 0.3 * energy.max()
    peaks = int(np.sum(energy > threshold))
    duration_min = len(waveform) / sample_rate / 60.0
    speech_rate_wpm = peaks / max(duration_min, 1e-6)

    # F0 pitch variance via autocorrelation on voiced frames
    f0_values = []
    hop = frame
    for i in range(0, len(waveform) - frame, hop):
        seg = waveform[i : i + frame]
        if np.sum(seg ** 2) < 1e-6:
            continue
        corr = np.correlate(seg, seg, mode="full")
        corr = corr[len(corr) // 2 :]
        if corr.size < 2:
            continue
        # Ignore lag 0, search in 50–400 Hz range
        min_lag = max(1, sample_rate // 400)
        max_lag = min(len(corr) - 1, sample_rate // 50)
        if max_lag <= min_lag:
            continue
        lag = min_lag + int(np.argmax(corr[min_lag:max_lag]))
        f0 = sample_rate / max(lag, 1)
        f0_values.append(f0)

    f0_var = float(np.var(f0_values)) if f0_values else 0.0
    f0_var_norm = min(f0_var / 1e5, 1.0)  # rough normalization

    # Urgency: blend of normalized rate and pitch variance
    rate_norm = min(speech_rate_wpm / 200.0, 1.0)
    urgency = float(np.clip(0.5 * rate_norm + 0.5 * f0_var_norm, 0.0, 1.0))

    return ProsodyFeatures(
        speech_rate_wpm=round(speech_rate_wpm, 1),
        f0_pitch_variance=round(f0_var, 2),
        interruption_overlap=0.0,
        urgency_score=round(urgency, 3),
    )


# ---------------------------------------------------------------------------
# Temperature scaling for calibrated probabilities (Stage 3B)
# ---------------------------------------------------------------------------


def temperature_scale(logit: float, temperature: float = 2.0) -> float:
    """Convert a raw logit to a calibrated probability via temperature scaling."""
    import math

    return 1.0 / (1.0 + math.exp(-logit / temperature))


# ---------------------------------------------------------------------------
# Asymmetric action rule (cognitive design notes §5 Challenge 2)
# ---------------------------------------------------------------------------


def asymmetric_action_rule(
    urgency: bool,
    authority: bool,
    secret_keeping: bool = False,
    off_channel_migration: bool = False,
    credential_or_money_request: bool = False,
) -> Tuple[str, float]:
    """
    Returns (risk_level, base_score).
    Urgency + Authority alone = Medium (Verify).
    Urgency + Authority + (secret-keeping OR off-channel migration OR
    credential/money/remote-access request) = Critical.
    """
    if urgency and authority and (
        secret_keeping or off_channel_migration or credential_or_money_request
    ):
        return "Critical", 0.95
    if urgency and authority:
        return "Medium", 0.55
    if urgency or authority:
        return "Low", 0.30
    return "Benign", 0.10
