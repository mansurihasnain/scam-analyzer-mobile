"""
Shared utilities: deterministic PII redaction (MaskFlow-style), Aho-Corasick
lexical scanner, prosody extraction, temperature scaling, and the asymmetric
action rule (cognitive design notes §5).
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Deterministic PII excision (MaskFlow-style checksum validators)
# ---------------------------------------------------------------------------

_COMMON_EMAIL_TLDS = (
    ".com", ".org", ".net", ".edu", ".gov", ".gov.in", ".in", ".co", ".co.in",
    ".io", ".ai", ".info", ".biz", ".me", ".us", ".uk",
)

_KNOWN_UPI_HANDLES = {
    "upi", "okicici", "oksbi", "okaxis", "okhdfcbank", "ybl", "ibl", "axl",
    "paytm", "apl", "fbl", "sbi", "icici", "hdfcbank", "kotak", "indus",
    "pnb", "boi", "cnrb", "barodampay", "federal", "airtel", "jio",
    "freecharge", "mobikwik", "slice", "cred", "fam", "pingpay", "wah",
    "axisbank", "ikwik", "timecosmos", "postbank", "unionbank",
}


@dataclass
class PIIMatch:
    entity_type: str
    placeholder: str
    start: int
    end: int
    original: str


def _verhoeff_check(num: str) -> bool:
    """Verhoeff checksum for Aadhaar (12-digit)."""
    if len(num) != 12 or not num.isdigit() or num[0] in ("0", "1"):
        return False
    d = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
        [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
        [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
        [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
        [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
        [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
        [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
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
    if not num.isdigit():
        return False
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


def _is_upi_handle(handle: str) -> bool:
    low = handle.lower()
    if low in _KNOWN_UPI_HANDLES:
        return True
    return not low.endswith(_COMMON_EMAIL_TLDS)


def redact_pii(text: str) -> Tuple[str, List[PIIMatch]]:
    """
    Deterministic PII redaction with mathematical checksum verification and
    non-overlapping span resolution.
    Replaces sensitive spans with typed placeholders (<AADHAAR_1>, <UPI_VPA_1>, ...).
    """
    # Collect candidate tuples: (priority, start, end, entity_type, original)
    candidates: List[Tuple[int, int, int, str, str]] = []

    # 1. GSTIN: 15 chars (must run before PAN so embedded PAN isn't double-matched)
    gstin_re = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")
    for m in gstin_re.finditer(text):
        candidates.append((1, m.start(), m.end(), "GSTIN", m.group(0)))

    # 2. Credit/Debit Card (Luhn): 13-19 digits (with optional spaces/hyphens)
    cc_re = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
    for m in cc_re.finditer(text):
        raw = re.sub(r"[ -]", "", m.group(0))
        if 13 <= len(raw) <= 19 and _luhn_check(raw):
            candidates.append((2, m.start(), m.end(), "BANK_ACCT", m.group(0)))

    # 3. Aadhaar: 12 digits (optionally space/hyphen-separated 4-4-4)
    aadhaar_re = re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")
    for m in aadhaar_re.finditer(text):
        raw = re.sub(r"[ -]", "", m.group(0))
        if _verhoeff_check(raw):
            candidates.append((3, m.start(), m.end(), "AADHAAR", m.group(0)))

    # 4. PAN: 10 chars (5 alpha, 4 digit, 1 alpha)
    pan_re = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
    for m in pan_re.finditer(text):
        candidates.append((4, m.start(), m.end(), "PAN", m.group(0)))

    # 5. IFSC: 4 alpha + '0' + 6 alphanumeric
    ifsc_re = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
    for m in ifsc_re.finditer(text):
        candidates.append((5, m.start(), m.end(), "IFSC", m.group(0)))

    # 6. UPI VPA vs Email: handle@psp
    at_re = re.compile(r"\b[\w.\-]{2,}@([\w.\-]{2,})\b")
    for m in at_re.finditer(text):
        domain = m.group(1)
        entity = "UPI_VPA" if _is_upi_handle(domain) else "EMAIL"
        candidates.append((6, m.start(), m.end(), entity, m.group(0)))

    # 7. Indian mobile: 10 digits (optional +91 / 0 prefix)
    mobile_re = re.compile(r"(?<!\d)(?:\+91[- ]?|0)?[6-9]\d{9}(?!\d)")
    for m in mobile_re.finditer(text):
        candidates.append((7, m.start(), m.end(), "MOBILE", m.group(0)))

    # Resolve overlaps: higher priority (lower number) and longer spans win.
    candidates.sort(key=lambda c: (c[0], c[1], -(c[2] - c[1])))
    accepted: List[Tuple[int, int, str, str]] = []
    for _, start, end, entity, orig in candidates:
        if any(not (end <= a_start or start >= a_end) for a_start, a_end, _, _ in accepted):
            continue
        accepted.append((start, end, entity, orig))

    # Number placeholders sequentially left-to-right
    accepted.sort(key=lambda x: x[0])
    counters: Dict[str, int] = {}
    matches: List[PIIMatch] = []
    for start, end, entity, orig in accepted:
        counters[entity] = counters.get(entity, 0) + 1
        placeholder = f"<{entity}_{counters[entity]}>"
        matches.append(PIIMatch(entity, placeholder, start, end, orig))

    # Apply replacements right-to-left to preserve offsets
    result = text
    for m in reversed(matches):
        result = result[: m.start] + m.placeholder + result[m.end :]
    return result, matches


# ---------------------------------------------------------------------------
# Aho-Corasick multi-pattern lexical scanner (Stage 3A)
# ---------------------------------------------------------------------------


class AhoCorasick:
    """Aho-Corasick automaton for multi-pattern keyword matching."""

    def __init__(self, patterns: List[str]):
        self.patterns = patterns
        self._build()

    def _build(self) -> None:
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

        queue: deque[int] = deque()
        for nxt in self.goto[0].values():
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
        seen: set[str] = set()
        node = 0
        for ch in text.lower():
            while node and ch not in self.goto[node]:
                node = self.fail[node]
            node = self.goto[node].get(ch, 0)
            if self.output[node]:
                for pat in self.output[node]:
                    if pat not in seen:
                        seen.add(pat)
                        matched.append(pat)
        return matched


SE_PATTERNS = [
    # Authority Impersonation (English + Hinglish)
    "digital arrest", "cbi", "rbi", "customs", "cyber crime", "cybercell",
    "cyber cell", "police officer", "inspector", "warrant", "arrest", "fir",
    "official secrets act", "supervision account", "forensic verification",
    "enforcement directorate", "narcotics", "ncb", "trai", "income tax",
    "supreme court", "high court", "magistrate", "clearance certificate",
    "money laundering", "pmla", "fedex", "dhl", "parcel seized",
    "fraud department", "customer care", "amazon account",
    "giraftar", "thanedar", "crime branch", "aadhaar misuse",
    # Artificial Urgency & Scarcity
    "within 2 hours", "within 15 minutes", "within 30 minutes", "in 15 minutes",
    "immediate arrest", "immediate action", "transfer immediately", "pay immediately",
    "right now", "arrest tonight", "freeze tonight", "today itself",
    "do not disconnect", "account freeze", "frozen", "suspended", "blocked",
    "deactivated", "sim block", "disconnected in 2 hours", "last warning",
    "pay now", "order placed", "unauthorized transaction",
    "turant", "abhi ke abhi", "band ho jayega",
    # Technical / Financial Extraction
    "otp", "upi pin", "cvv", "mpin", "atm pin", "anydesk", "teamviewer",
    "rustdesk", "quicksupport", "screen share", "remote access",
    "verification transfer", "safe account", "escrow account", "rbi account",
    "kyc update", "pan update", "refund link", "collect request",
    "enter your pin", "transfer your funds", "send money", "pay fine",
    "bail amount", "press 1", "press 2", "already paid",
    "paise bhejo", "otp batao", "scan qr",
    # Coercive Isolation
    "do not tell anyone", "don't tell anyone", "tell your family",
    "inform your family", "stay on the call", "stay on video", "do not hang up",
    "national security", "official secrets", "must not tell",
    "confidential investigation", "keep this secret", "don't talk to anyone",
    "close the door", "lock the room", "kisi ko mat batana",
    "ghar walon ko mat", "call mat katna",
    # Reciprocity & Good Cop / Bad Cop
    "trying to help you", "clear your name quietly", "save your career",
    "my senior officer", "senior inspector", "on humanitarian grounds",
    "cooperate with me", "if you cooperate", "reduce the penalty",
    "madad karna chahta", "bina case ke",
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
    if len(waveform) == 0 or sample_rate <= 0:
        return ProsodyFeatures(0.0, 0.0, 0.0, 0.0)

    # Energy envelope (10 ms frames)
    frame = max(1, sample_rate // 100)
    n_frames = (len(waveform) - frame) // frame
    if n_frames <= 0:
        return ProsodyFeatures(0.0, 0.0, 0.0, 0.0)

    frames = waveform[: n_frames * frame].reshape(n_frames, frame)
    energy = np.sum(frames * frames, axis=1)
    max_e = float(energy.max())
    if max_e < 1e-9:
        return ProsodyFeatures(0.0, 0.0, 0.0, 0.0)
    energy_norm = energy / max_e

    # Speech rate proxy: rising transitions above 0.25 of peak energy
    active = energy_norm > 0.25
    rising_edges = int(np.sum(active[1:] & (~active[:-1]))) + (1 if active[0] else 0)
    duration_min = len(waveform) / sample_rate / 60.0
    speech_rate_wpm = rising_edges / max(duration_min, 1e-6)

    # F0 pitch variance via autocorrelation on voiced frames
    f0_values: List[float] = []
    min_lag = max(1, sample_rate // 400)
    max_lag = min(frame - 1, sample_rate // 50)
    if max_lag > min_lag:
        for seg in frames:
            if float(np.dot(seg, seg)) < 1e-5:
                continue
            corr = np.correlate(seg, seg, mode="full")[frame - 1 :]
            if corr.size <= max_lag or corr[0] <= 1e-8:
                continue
            seg_slice = corr[min_lag:max_lag]
            rel_idx = int(np.argmax(seg_slice))
            if seg_slice[rel_idx] > 0.3 * corr[0]:
                lag = min_lag + rel_idx
                f0_values.append(sample_rate / max(lag, 1))

    f0_var = float(np.var(f0_values)) if len(f0_values) >= 2 else 0.0
    f0_var_norm = min(f0_var / 1e4, 1.0)

    rate_norm = min(speech_rate_wpm / 220.0, 1.0)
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
    t = max(float(temperature), 1e-3)
    scaled = max(min(logit / t, 60.0), -60.0)
    return 1.0 / (1.0 + math.exp(-scaled))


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
    if authority and (secret_keeping or credential_or_money_request):
        return "Critical", 0.90
    if urgency and credential_or_money_request:
        return "High", 0.80
    if urgency and authority:
        return "Medium", 0.55
    if urgency or authority or credential_or_money_request or secret_keeping:
        return "Low", 0.35
    return "Benign", 0.10
