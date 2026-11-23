"""
Stage 4 - Cognitive Tactical Explanation Engine (on-device SLM).

Architecture design notes section 4:
- Sequential memory swap: unload ASR buffers before SLM activation (mmap read-only).
- Grammar-constrained JSON decoding (GBNF / XGrammar) - flat, non-recursive schema.
- Field order: evidence before classification.
- SLM options: Qwen3 0.6B, Gemma 3 1B, Qwen3 1.7B, Llama 3.2 1B/3B, Phi-4 Mini,
  or OS Gemini Nano via Android AICore.

cognitive design notes section 3/4:
- Exact JSON output schema: overall_risk_score, threat_verdict, tactics_detected
  (tactic, confidence, timestamp, exact_quote, psychological_explanation),
  reality_check_facts, recommended_verification_steps.
- LLM system prompt: Cognitive Deconstructor - quote binding, second-person empathy,
  contrast illusion vs reality, false-positive guardrails.

This module renders the ExplainerOutput (schema.AnalyzerOutput) either from a local
SLM (llama.cpp / ExecuTorch GBNF, stubbed here) or a deterministic template fallback
so the pipeline is fully runnable without model weights.
"""

from __future__ import annotations

from typing import List, Optional

from schema import (
    AnalyzerOutput,
    DetectedTactic,
    GBNF_GRAMMAR,
    REALITY_CHECK_FACTS,
    RECOMMENDED_STEPS,
    SCHEMA_PROMPT_TEMPLATE,
)
from stage1_acoustic import Stage1Output
from stage3_triage import TriageResult


class Stage4Explainer:
    def __init__(
        self,
        slm_backend: Optional[str] = None,
        model_path: Optional[str] = None,
        use_grammar: bool = True,
    ):
        self.slm_backend = slm_backend
        self.model_path = model_path
        self.use_grammar = use_grammar
        self._model = None

    def explain(
        self,
        triage: TriageResult,
        stage1: Stage1Output,
        deepfake_score: Optional[float] = None,
        deepfake_verdict: Optional[str] = None,
    ) -> AnalyzerOutput:
        transcript = triage.sanitized_transcript
        tactic_scores = triage.tactic_scores
        overall_risk = triage.overall_risk
        escalate = triage.escalate

        tactics_detected: List[DetectedTactic] = []
        lines = transcript.split("\n")

        # Maps each Stage 3 tactic key -> (display name, quote-binding keywords)
        TACTIC_KEY_TO_INFO = {
            "TACTIC_AUTHORITY_IMPERSONATION": (
                "Authority Impersonation",
                ["cbi", "rbi", "customs", "inspector", "warrant", "arrest",
                 "digital arrest", "official secrets"],
            ),
            "TACTIC_ARTIFICIAL_URGENCY": (
                "Artificial Urgency & Scarcity",
                ["within 2 hours", "immediate", "tonight", "do not disconnect",
                 "account freeze", "suspended"],
            ),
            "TACTIC_OTP_FINANCIAL_EXTRACTION": (
                "Technical / Financial Extraction",
                ["otp", "upi", "transfer", "safe account", "verification",
                 "anydesk", "screen share"],
            ),
            "TACTIC_PSYCHOLOGICAL_MANIPULATION": (
                "Coercive Isolation",
                ["do not tell", "stay on the call", "family", "national security"],
            ),
        }

        used_quotes = set()
        for key, (tactic, keywords) in TACTIC_KEY_TO_INFO.items():
            conf = tactic_scores.get(key, 0)
            if conf < 0.30:
                continue
            quote = self._find_quote(lines, keywords, used_quotes)
            used_quotes.add(quote)
            explanation = self._explain_tactic(tactic, quote)
            tactics_detected.append(
                DetectedTactic(
                    tactic=tactic,
                    confidence=round(conf, 3),
                    timestamp=self._timestamp_for(lines, quote),
                    exact_quote=quote,
                    psychological_explanation=explanation,
                )
            )

        risk_score = int(round(overall_risk * 100))
        verdict = self._verdict(risk_score, tactics_detected, deepfake_verdict)

        reality_facts = list(REALITY_CHECK_FACTS)
        steps = list(RECOMMENDED_STEPS)

        if deepfake_verdict == "synthetic":
            reality_facts.insert(
                0,
                "Acoustic forensics detected synthetic vocoder artifacts - this caller "
                "may be using an AI voice clone.",
            )
            steps.insert(
                0,
                "If the caller sounds like someone you know but demands money, hang up "
                "and call them back on their known number.",
            )

        return AnalyzerOutput(
            overall_risk_score=risk_score,
            threat_verdict=verdict,
            tactics_detected=tactics_detected,
            deepfake_spoof_score=deepfake_score,
            deepfake_verdict=deepfake_verdict,
            reality_check_facts=reality_facts,
            recommended_verification_steps=steps,
            escalation_threshold_crossed=escalate,
            phase="deep_path" if escalate else "fast_path",
        )

    def _find_quote(self, lines: List[str], keywords: List[str], used: set) -> str:
        for line in lines:
            low = line.lower()
            if any(k in low for k in keywords) and line not in used:
                return line
        for line in lines:
            if ":" in line and line not in used:
                return line
        return lines[0] if lines else "No transcript available."

    def _timestamp_for(self, lines: List[str], quote: str) -> str:
        return "00:00 - 00:30"

    def _explain_tactic(self, tactic: str, quote: str) -> str:
        explanations = {
            "Authority Impersonation": (
                "The caller is invoking the name of a law-enforcement or regulatory "
                "agency to trigger automatic obedience and panic, making you comply "
                "without verifying their identity."
            ),
            "Artificial Urgency & Scarcity": (
                "The caller is imposing a fake deadline so your rational mind does not "
                "have time to evaluate whether the demand is legitimate."
            ),
            "Technical / Financial Extraction": (
                "The caller is steering you toward an irreversible action - sharing an "
                "OTP, installing remote-access software, or moving money - disguised as "
                "a verification step."
            ),
            "Coercive Isolation": (
                "The caller is cutting you off from family, lawyers, or your bank so you "
                "cannot ground-check their claims with someone you trust."
            ),
            "Reciprocity & Good Cop / Bad Cop": (
                "The caller alternates threats with a sympathetic 'helper' persona to "
                "build false trust after creating terror."
            ),
            "AI Voice Clone / Deepfake": (
                "Acoustic forensics detected synthetic voice artifacts - the caller may "
                "be impersonating someone you know using AI voice cloning."
            ),
        }
        return explanations.get(
            tactic,
            "The caller is using psychological pressure to manipulate your compliance.",
        )

    def _verdict(self, risk_score: int, tactics: List[DetectedTactic], deepfake: Optional[str]) -> str:
        if risk_score >= 80:
            base = "Critical"
        elif risk_score >= 50:
            base = "High"
        elif risk_score >= 30:
            base = "Medium"
        else:
            base = "Low"
        tactic_names = ", ".join(t.tactic for t in tactics) or "no specific tactic"
        if deepfake == "synthetic":
            return f"{base}: AI Voice Clone + {tactic_names}"
        return f"{base}: {tactic_names}"

    def build_system_prompt(
        self,
        transcript: str,
        prosody: str,
        triage_tags: str,
        deepfake_score: Optional[float],
    ) -> str:
        return SCHEMA_PROMPT_TEMPLATE.format(
            transcript=transcript,
            prosody=prosody,
            triage_tags=triage_tags,
            deepfake_score=deepfake_score if deepfake_score is not None else "not available",
        )

    def get_gbnf_grammar(self) -> str:
        return GBNF_GRAMMAR
