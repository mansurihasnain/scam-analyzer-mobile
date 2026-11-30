"""
Stage 3 - Deterministic PII Excision & Semantic Triage Gate.

Architecture design notes section 3:
- Sub-Stage 3A: Aho-Corasick pattern scanner + MaskFlow checksum PII excision
  (<AADHAAR_1>, <UPI_VPA_1>, <IFSC_1>, <GSTIN_1>, ...) - sub-millisecond.
- Sub-Stage 3B: Multi-label tactical scorer + optional ONNX/HF neural classifier
  with calibrated thresholds, asymmetric action rule, and Stage 1A deepfake fusion.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from stage1_acoustic import Stage1Output
from stage2_asr import ASRResult
from utils import AhoCorasick, SE_PATTERNS, asymmetric_action_rule, redact_pii, temperature_scale

TACTIC_DISPLAY_NAMES = {
    "TACTIC_AUTHORITY_IMPERSONATION": "Authority Impersonation",
    "TACTIC_ARTIFICIAL_URGENCY": "Artificial Urgency & Scarcity",
    "TACTIC_OTP_FINANCIAL_EXTRACTION": "Technical / Financial Extraction",
    "TACTIC_PSYCHOLOGICAL_MANIPULATION": "Coercive Isolation",
    "TACTIC_RECIPROCITY": "Reciprocity & Good Cop / Bad Cop",
    "TACTIC_DEEPFAKE": "AI Voice Clone / Deepfake",
}

TACTIC_MARKERS: Dict[str, List[str]] = {
    "TACTIC_AUTHORITY_IMPERSONATION": [
        "cbi", "rbi", "customs", "cyber crime", "cybercell", "cyber cell",
        "police", "inspector", "warrant", "arrest", "fir", "official secrets",
        "digital arrest", "enforcement directorate", "narcotics", "ncb", "trai",
        "supreme court", "high court", "magistrate", "money laundering",
        "fraud department", "amazon account",
        "giraftar", "crime branch", "fedex", "dhl",
    ],
    "TACTIC_ARTIFICIAL_URGENCY": [
        "within 2 hours", "within 15 minutes", "within 30 minutes", "in 15 minutes",
        "immediate arrest", "immediate action", "transfer immediately", "pay immediately",
        "right now", "arrest tonight", "freeze tonight", "do not disconnect",
        "account freeze", "frozen", "suspended", "blocked", "deactivated",
        "last warning", "pay now", "order placed", "unauthorized transaction",
        "turant", "abhi ke abhi", "band ho jayega",
    ],
    "TACTIC_OTP_FINANCIAL_EXTRACTION": [
        "otp", "upi pin", "cvv", "mpin", "atm pin", "anydesk", "teamviewer",
        "rustdesk", "quicksupport", "screen share", "remote access",
        "verification transfer", "safe account", "escrow account", "kyc update",
        "supervision account", "transfer your funds", "send money", "pay fine",
        "bail amount", "press 1", "press 2", "already paid",
        "paise bhejo", "otp batao", "scan qr", "collect request",
    ],
    "TACTIC_PSYCHOLOGICAL_MANIPULATION": [
        "do not tell", "don't tell", "must not tell", "tell your family",
        "inform your family", "stay on the call", "stay on video", "do not hang up",
        "national security", "official secrets", "clear your name quietly",
        "keep this secret", "confidential investigation", "close the door",
        "kisi ko mat batana", "call mat katna",
    ],
    "TACTIC_RECIPROCITY": [
        "trying to help you", "clear your name quietly", "save your career",
        "my senior officer", "senior inspector", "on humanitarian grounds",
        "cooperate with me", "if you cooperate", "reduce the penalty",
        "madad karna chahta",
    ],
}


_COMPILED_MARKERS: Dict[str, List[re.Pattern[str]]] = {
    key: [re.compile(rf"(?<!\w){re.escape(m)}(?!\w)") for m in markers]
    for key, markers in TACTIC_MARKERS.items()
}

_BANK_ADVISORY_RE = re.compile(
    r"\b(?:never|will not|won't|do not|don't)\s+(?:ask|request)\s+(?:for\s+)?(?:your\s+)?(?:otp|pin|cvv|upi pin)\b"
)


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
    keyword_hits: List[str] = field(default_factory=list)


def _saturating_score(hits: int, extra_boost: float = 0.0) -> float:
    """Map discrete pattern hits -> calibrated pre-temperature score in [0, 0.99]."""
    if hits <= 0 and extra_boost <= 0.0:
        return 0.0
    # 1 hit -> ~0.46, 2 hits -> ~0.78, 3+ hits -> ~0.92+
    base = 1.0 - math.exp(-0.72 * hits) if hits > 0 else 0.0
    return round(min(max(base + extra_boost, 0.0), 0.99), 3)


class Stage3TriageGate:
    def __init__(
        self,
        tau: float = 0.70,
        temperature: float = 2.0,
        pii_redaction: bool = True,
        use_neural_classifier: bool = False,
        classifier_model=None,
        classifier_tokenizer=None,
        classifier_model_path: Optional[str] = None,
    ):
        self.tau = tau
        self.temperature = temperature
        self.pii_redaction = pii_redaction
        self.scanner = AhoCorasick(SE_PATTERNS)
        self.use_neural = use_neural_classifier
        self.classifier_model = classifier_model
        self.classifier_tokenizer = classifier_tokenizer
        if self.use_neural and self.classifier_model is None and classifier_model_path:
            self._try_load_neural_classifier(classifier_model_path)

    def _try_load_neural_classifier(self, model_path: str) -> None:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.classifier_tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.classifier_model = AutoModelForSequenceClassification.from_pretrained(
                model_path
            )
            self.classifier_model.eval()
        except Exception:
            self.classifier_model = None
            self.classifier_tokenizer = None

    def lexical_scan_and_redact(self, transcript: str) -> Tuple[str, list, List[str]]:
        if self.pii_redaction:
            sanitized, matches = redact_pii(transcript)
        else:
            sanitized, matches = transcript, []
        hits = self.scanner.scan(sanitized)
        return sanitized, matches, hits

    def classify_tactics(
        self,
        sanitized_transcript: str,
        speaker_segments: list,
        prosody_urgency: float,
        keyword_hits: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        text_l = sanitized_transcript.lower()
        scores: Dict[str, float] = {}

        if not text_l.strip():
            for key in TACTIC_MARKERS:
                scores[key] = 0.0
            return scores

        # Strip legitimate bank anti-fraud advisory phrases before extraction scan
        scan_text = _BANK_ADVISORY_RE.sub("", text_l)

        for key, patterns in _COMPILED_MARKERS.items():
            target = scan_text if key == "TACTIC_OTP_FINANCIAL_EXTRACTION" else text_l
            hits = sum(1 for pat in patterns if pat.search(target))
            extra = 0.0
            if key == "TACTIC_ARTIFICIAL_URGENCY" and hits > 0:
                extra = 0.20 * float(prosody_urgency)
            scores[key] = _saturating_score(hits, extra_boost=extra)

        # Incorporate Aho-Corasick multi-pattern hit density as slight corroboration
        if keyword_hits and max(scores.values(), default=0.0) > 0.0:
            density_boost = min(len(keyword_hits) * 0.02, 0.12)
            top_key = max(scores, key=lambda k: scores[k])
            scores[top_key] = round(min(scores[top_key] + density_boost, 0.99), 3)

        if self.use_neural and self.classifier_model is not None and self.classifier_tokenizer is not None:
            try:
                import torch

                inputs = self.classifier_tokenizer(
                    sanitized_transcript,
                    return_tensors="pt",
                    truncation=True,
                    max_length=256,
                )
                with torch.no_grad():
                    logits = self.classifier_model(**inputs).logits.squeeze(0)
                probs = torch.sigmoid(logits / self.temperature).numpy()
                label_map = [
                    "TACTIC_AUTHORITY_IMPERSONATION",
                    "TACTIC_ARTIFICIAL_URGENCY",
                    "TACTIC_OTP_FINANCIAL_EXTRACTION",
                    "TACTIC_PSYCHOLOGICAL_MANIPULATION",
                ]
                for i, lab in enumerate(label_map):
                    if i < len(probs):
                        scores[lab] = round(max(scores.get(lab, 0.0), float(probs[i])), 3)
            except Exception:
                pass

        return scores

    def _logit(self, p: float) -> float:
        p = min(max(p, 1e-6), 1.0 - 1e-6)
        return math.log(p / (1.0 - p))

    def run(
        self,
        asr_result: ASRResult,
        stage1: Stage1Output,
        deepfake_score: Optional[float] = None,
    ) -> TriageResult:
        transcript = "\n".join(
            f"{s.speaker}: {s.text}" for s in asr_result.segments if s.text and s.text.strip()
        )

        sanitized, pii_matches, keyword_hits = self.lexical_scan_and_redact(transcript)

        tactic_scores = self.classify_tactics(
            sanitized, asr_result.segments, stage1.overall_urgency, keyword_hits=keyword_hits
        )

        df_score = (
            deepfake_score if deepfake_score is not None else stage1.deepfake_spoof_score
        )
        if df_score is not None and df_score >= 0.70:
            tactic_scores["TACTIC_DEEPFAKE"] = round(float(df_score), 3)

        text_l = sanitized.lower()
        urgency = tactic_scores.get("TACTIC_ARTIFICIAL_URGENCY", 0.0) >= 0.45
        authority = tactic_scores.get("TACTIC_AUTHORITY_IMPERSONATION", 0.0) >= 0.45
        secret = any(
            m in text_l
            for m in ("do not tell", "don't tell", "must not tell", "official secrets", "keep this secret", "kisi ko mat batana")
        )
        off_channel = any(
            m in text_l for m in ("skype", "whatsapp", "telegram", "signal", "video call")
        )
        money = any(
            m in text_l
            for m in (
                "otp", "upi", "cvv", "mpin", "transfer", "safe account",
                "supervision account", "anydesk", "teamviewer", "rustdesk", "send money",
            )
        )
        asymmetry = asymmetric_action_rule(urgency, authority, secret, off_channel, money)

        max_tactic = max(tactic_scores.values(), default=0.0)
        asym_level, asym_base = asymmetry

        # Combine tactical evidence with asymmetric rule & acoustic deepfake risk
        if max_tactic <= 0.0 and asym_level == "Benign":
            overall_risk_calibrated = 0.0
        else:
            raw_risk = max_tactic
            if asym_level in ("Critical", "High", "Medium"):
                raw_risk = max(raw_risk, asym_base)
            # Deepfake + money/urgency/authority boosts escalation likelihood
            if df_score is not None and df_score >= 0.80 and (money or urgency or authority):
                raw_risk = max(raw_risk, 0.92)
            overall_risk_calibrated = temperature_scale(
                self._logit(raw_risk), self.temperature
            )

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
                tactics_detected.append(
                    {
                        "tactic": TACTIC_DISPLAY_NAMES.get(
                            tactic,
                            tactic.replace("TACTIC_", "").replace("_", " ").title(),
                        ),
                        "confidence": round(float(prob), 3),
                    }
                )

        return TriageResult(
            sanitized_transcript=sanitized,
            pii_matches=pii_matches,
            tactic_scores=tactic_scores,
            overall_risk=round(overall_risk_calibrated, 3),
            risk_level=risk_level,
            escalate=escalate,
            tactics_detected=tactics_detected,
            asymmetry=asymmetry,
            keyword_hits=keyword_hits,
        )
