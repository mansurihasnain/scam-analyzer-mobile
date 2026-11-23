"""
Stage 3 - Deterministic PII Excision & Semantic Triage Gate.

Architecture design notes section 3:
- Sub-Stage 3A: aho-corasick (280+ SE patterns) + MaskFlow checksum PII
  excision (<AADHAAR_1>, <UPI_VPA_1>, ...) - sub-millisecond.
- Sub-Stage 3B: INT8 ONNX sequence classifier (DeBERTa-v3-xsmall / MiniLM-L6 /
  multilingual-e5-small) with multi-label tactical heads:
  TACTIC_AUTHORITY_IMPERSONATION, TACTIC_ARTIFICIAL_URGENCY,
  TACTIC_OTP_FINANCIAL_EXTRACTION, TACTIC_PSYCHOLOGICAL_MANIPULATION.
- Temperature scaling + calibrated thresholds:
  risk < 0.30 benign; 0.30-0.70 ambiguous caution; >= 0.70 escalate to Stage 4.

Also implements cognitive design notes section 5 asymmetric action rule and fast-path triage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from schema import AnalyzerOutput
from stage1_acoustic import Stage1Output
from stage2_asr import ASRResult
from utils import AhoCorasick, SE_PATTERNS, asymmetric_action_rule, redact_pii, temperature_scale

TACTIC_DISPLAY_NAMES = {
    "TACTIC_AUTHORITY_IMPERSONATION": "Authority Impersonation",
    "TACTIC_ARTIFICIAL_URGENCY": "Artificial Urgency & Scarcity",
    "TACTIC_OTP_FINANCIAL_EXTRACTION": "Technical / Financial Extraction",
    "TACTIC_PSYCHOLOGICAL_MANIPULATION": "Coercive Isolation",
}


@dataclass
class TriageResult:
    sanitized_transcript: str
    pii_matches: list
    tactic_scores: Dict[str, float]
    overall_risk: float
    risk_level: str
    escalate: bool
    tactics_detected: List[Dict]
    asymmetry: Tuple[str, float]


class Stage3TriageGate:
    def __init__(
        self,
        tau: float = 0.70,
        temperature: float = 2.0,
        use_neural_classifier: bool = False,
        classifier_model=None,
        classifier_tokenizer=None,
    ):
        self.tau = tau
        self.temperature = temperature
        self.scanner = AhoCorasick(SE_PATTERNS)
        self.use_neural = use_neural_classifier
        self.classifier_model = classifier_model
        self.classifier_tokenizer = classifier_tokenizer

    def lexical_scan_and_redact(self, transcript: str) -> Tuple[str, list, List[str]]:
        sanitized, matches = redact_pii(transcript)
        hits = self.scanner.scan(transcript)
        return sanitized, matches, hits

    def classify_tactics(
        self,
        sanitized_transcript: str,
        speaker_segments: list,
        prosody_urgency: float,
    ) -> Dict[str, float]:
        text_l = sanitized_transcript.lower()
        scores: Dict[str, float] = {}

        authority_marks = [
            "cbi", "rbi", "customs", "cyber crime", "police", "inspector",
            "warrant", "arrest", "fir", "official secrets", "digital arrest",
        ]
        authority_score = sum(1 for m in authority_marks if m in text_l) / len(authority_marks)
        scores["TACTIC_AUTHORITY_IMPERSONATION"] = round(min(authority_score * 1.5 + 0.1, 0.99), 3)

        urgency_marks = [
            "within 2 hours", "immediate", "tonight", "do not disconnect",
            "account freeze", "suspended", "blocked",
        ]
        urgency_text = sum(1 for m in urgency_marks if m in text_l) / len(urgency_marks)
        urgency_score = 0.6 * urgency_text + 0.4 * prosody_urgency
        scores["TACTIC_ARTIFICIAL_URGENCY"] = round(min(urgency_score, 0.99), 3)

        extraction_marks = [
            "otp", "upi pin", "anydesk", "teamviewer", "rustdesk", "screen share",
            "remote access", "verification transfer", "safe account", "kyc",
            "supervision account",
        ]
        extraction_score = sum(1 for m in extraction_marks if m in text_l) / len(extraction_marks)
        scores["TACTIC_OTP_FINANCIAL_EXTRACTION"] = round(min(extraction_score * 1.6 + 0.1, 0.99), 3)

        isolation_marks = [
            "do not tell anyone", "stay on the call", "national security",
            "official secrets", "quietly", "family",
        ]
        isolation_score = sum(1 for m in isolation_marks if m in text_l) / len(isolation_marks)
        scores["TACTIC_PSYCHOLOGICAL_MANIPULATION"] = round(min(isolation_score * 1.5 + 0.1, 0.99), 3)

        if self.use_neural and self.classifier_model is not None:
            try:
                import torch
                inputs = self.classifier_tokenizer(
                    sanitized_transcript, return_tensors="pt",
                    truncation=True, max_length=256
                )
                with torch.no_grad():
                    logits = self.classifier_model(**inputs).logits.squeeze(0)
                probs = torch.sigmoid(logits / self.temperature).numpy()
                label_map = list(scores.keys())
                for i, lab in enumerate(label_map):
                    if i < len(probs):
                        scores[lab] = round(float(probs[i]), 3)
            except Exception:
                pass

        return scores

    def _logit(self, p: float) -> float:
        import math
        p = min(max(p, 1e-6), 1 - 1e-6)
        return math.log(p / (1 - p))

    def run(self, asr_result: ASRResult, stage1: Stage1Output) -> TriageResult:
        transcript = "\n".join(
            f"{s.speaker}: {s.text}" for s in asr_result.segments if s.text
        )

        sanitized, pii_matches, keyword_hits = self.lexical_scan_and_redact(transcript)

        tactic_scores = self.classify_tactics(
            sanitized, asr_result.segments, stage1.overall_urgency
        )

        overall_risk = max(tactic_scores.values()) if tactic_scores else 0.0
        overall_risk_calibrated = temperature_scale(self._logit(overall_risk), self.temperature)

        if overall_risk_calibrated >= self.tau:
            risk_level = "Critical"
        elif overall_risk_calibrated >= 0.30:
            risk_level = "Medium"
        elif overall_risk_calibrated >= 0.15:
            risk_level = "Low"
        else:
            risk_level = "Benign"

        escalate = overall_risk_calibrated >= self.tau

        tactics_detected = []
        for tactic, prob in tactic_scores.items():
            if prob >= 0.30:
                tactics_detected.append({
                    "tactic": TACTIC_DISPLAY_NAMES.get(
                        tactic, tactic.replace("TACTIC_", "").replace("_", " ").title()
                    ),
                    "confidence": round(float(prob), 3),
                })

        urgency = tactic_scores.get("TACTIC_ARTIFICIAL_URGENCY", 0) >= 0.5
        authority = tactic_scores.get("TACTIC_AUTHORITY_IMPERSONATION", 0) >= 0.5
        secret = "do not tell" in sanitized.lower() or "official secrets" in sanitized.lower()
        off_channel = "skype" in sanitized.lower() or "whatsapp" in sanitized.lower()
        money = any(m in sanitized.lower() for m in ["otp", "upi", "transfer", "safe account"])
        asymmetry = asymmetric_action_rule(urgency, authority, secret, off_channel, money)

        return TriageResult(
            sanitized_transcript=sanitized,
            pii_matches=pii_matches,
            tactic_scores=tactic_scores,
            overall_risk=round(overall_risk_calibrated, 3),
            risk_level=risk_level,
            escalate=escalate,
            tactics_detected=tactics_detected,
            asymmetry=asymmetry,
        )
