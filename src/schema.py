"""
Output schema for the Cognitive Social-Engineering Analyzer (Stage 4).

This mirrors the deterministic JSON payload specified in cognitive design notes so the
explainer's output is directly consumable by the UI and by downstream reporting
(e.g., cybercrime portal submissions / FIR drafts).
"""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class DetectedTactic(BaseModel):
    tactic: Literal[
        "Authority Impersonation",
        "Artificial Urgency & Scarcity",
        "Coercive Isolation",
        "Technical / Financial Extraction",
        "Reciprocity & Good Cop / Bad Cop",
        "AI Voice Clone / Deepfake",
    ] = Field(
        ...,
        description="Social-engineering tactic class from the taxonomy.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Calibrated confidence (0.0–1.0) after temperature scaling.",
    )
    timestamp: str = Field(
        ...,
        description="Caller-utterance timestamp range, e.g. '00:14 - 00:42'.",
    )
    exact_quote: str = Field(
        ...,
        description="Verbatim transcript quote bound to this tactic (quote binding).",
    )
    psychological_explanation: str = Field(
        ...,
        description="Second-person, plain-language explanation of the manipulation.",
    )


class AnalyzerOutput(BaseModel):
    overall_risk_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Overall risk score 0–100.",
    )
    threat_verdict: str = Field(
        ...,
        description="Human-readable verdict, e.g. 'Critical: Authority Impersonation & Coercive Isolation (Digital Arrest Pattern)'.",
    )
    tactics_detected: List[DetectedTactic] = Field(
        default_factory=list,
        description="Enumerated detected tactics with bound quotes.",
    )
    deepfake_spoof_score: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Optional Stage 1A audio deepfake spoof probability (ResNet18+Bi-GRU).",
    )
    deepfake_verdict: Optional[str] = Field(
        None,
        description="'synthetic' | 'human' | None — set when Stage 1A runs.",
    )
    reality_check_facts: List[str] = Field(
        default_factory=list,
        description="Contrast between attacker's claims and institutional reality.",
    )
    recommended_verification_steps: List[str] = Field(
        default_factory=list,
        description="Actionable verification steps for the victim.",
    )
    escalation_threshold_crossed: bool = Field(
        False,
        description="True when Stage 3 calibrated risk >= tau (0.70).",
    )
    phase: Literal["fast_path", "deep_path"] = Field(
        "fast_path",
        description="Which pipeline phase produced this output.",
    )

    @field_validator("overall_risk_score")
    def _score_range(cls, v: int) -> int:
        if not 0 <= v <= 100:
            raise ValueError("risk score must be 0-100")
        return v


# GBNF grammar for constrained decoding (llama.cpp / XGrammar). Kept flat and
# non-recursive per architecture design notes §4 to avoid parser crashes and slow sampling.
GBNF_GRAMMAR = r'''
root ::= object
object ::= "{" ws "\"overall_risk_score\"" ws ":" ws number ws "," ws "\"threat_verdict\"" ws ":" ws string ws "," ws "\"tactics_detected\"" ws ":" ws tactic-array ws "," ws "\"deepfake_spoof_score\"" ws ":" ws number-or-null ws "," ws "\"deepfake_verdict\"" ws ":" ws deepfake-verdict-or-null ws "," ws "\"reality_check_facts\"" ws ":" ws string-array ws "," ws "\"recommended_verification_steps\"" ws ":" ws string-array ws "," ws "\"escalation_threshold_crossed\"" ws ":" ws boolean ws "," ws "\"phase\"" ws ":" ws phase-enum ws "}" ws
tactic-array ::= "[" ws (tactic-item (ws "," ws tactic-item)*)? ws "]"
tactic-item ::= "{" ws "\"tactic\"" ws ":" ws tactic-enum ws "," ws "\"confidence\"" ws ":" ws number ws "," ws "\"timestamp\"" ws ":" ws string ws "," ws "\"exact_quote\"" ws ":" ws string ws "," ws "\"psychological_explanation\"" ws ":" ws string ws "}" ws
string-array ::= "[" ws (string (ws "," ws string)*)? ws "]"
tactic-enum ::= "\"Authority Impersonation\"" | "\"Artificial Urgency & Scarcity\"" | "\"Coercive Isolation\"" | "\"Technical / Financial Extraction\"" | "\"Reciprocity & Good Cop / Bad Cop\"" | "\"AI Voice Clone / Deepfake\""
phase-enum ::= "\"fast_path\"" | "\"deep_path\""
deepfake-verdict-or-null ::= "\"synthetic\"" | "\"human\"" | "null"
number-or-null ::= number | "null"
string ::= "\"" ([^"\\] | "\\" .)* "\""
number ::= "-"? (0 | [1-9][0-9]*) ("." [0-9]+)?
boolean ::= "true" | "false"
ws ::= [ \t\n\r]*
'''


SCHEMA_PROMPT_TEMPLATE = """You are an expert Cognitive Security Analyst and Behavioral Psychologist \
specializing in financial fraud and social-engineering.

Analyze the provided call transcript ([CALLER_1] = caller, [USER] = receiver).
Your goal is NOT merely to label the call "scam / not scam", but to deconstruct the \
psychological manipulation so the receiver immediately understands the trick being \
played on their mind.

Analytical rules:
1. QUOTE BINDING — every identified tactic must be anchored to an exact quote and \
timestamp from the transcript.
2. SECOND-PERSON EMPATHY — write psychological_explanation directly to the user \
("The caller is trying to make you feel…") in plain, calm, non-judgmental language.
3. CONTRAST THE ILLUSION WITH REALITY — contrast what the attacker wants the victim \
to believe against how banks, RBI, TRAI, or police actually operate.
4. FALSE POSITIVE GUARDRAILS — legitimate bank fraud alerts may ask "Did you just \
attempt a transaction of X?" but will NEVER ask for an OTP, UPI PIN, screen share, \
or transfer to a "safe account."
5. Output valid JSON only, matching the provided schema exactly. Do not add \
markdown fences, commentary, or trailing text.

Transcript:
{transcript}

Prosody markers:
{prosody}

Triage tags (Stage 3):
{triage_tags}

Deepfake spoof score (Stage 1A): {deepfake_score}

Output JSON:
"""

# Reality-check fact bank (India-specific, from cognitive design notes)
REALITY_CHECK_FACTS = [
    "Indian law enforcement (Police, CBI, ED, Customs) NEVER conducts interrogations "
    "or 'arrests' over WhatsApp or Skype video calls.",
    "The RBI does not have 'supervision' or 'forensic verification' bank accounts "
    "for citizens to transfer money into.",
    "No agency will ever forbid you from speaking to a lawyer or family member.",
    "Banks will never ask you to share your OTP, UPI PIN, or CVV over a phone call.",
    "A 'Digital Arrest' is not a legal procedure in Indian law.",
]

# Recommended verification steps (India-specific)
RECOMMENDED_STEPS = [
    "Hang up immediately—do not ask the caller for permission to disconnect.",
    "Do not call back the number that called you; look up the official agency/bank "
    "number independently.",
    "Report the number and incident on the National Cyber Crime Portal "
    "(cybercrime.gov.in) or dial 1930.",
    "Do not install any remote-access app (AnyDesk, TeamViewer, RustDesk) at a "
    "caller's request.",
]
