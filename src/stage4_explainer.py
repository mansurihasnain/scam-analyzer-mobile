"""
Stage 4 - Cognitive Tactical Explanation Engine (on-device SLM + fallback).

Renders AnalyzerOutput (schema.AnalyzerOutput) via:
  1. Local llama.cpp GBNF-constrained JSON decoding when ``slm_backend="llama_cpp"``
     and a valid ``model_path`` is provided.
  2. Deterministic Cognitive Deconstructor template fallback so the pipeline runs
     reliably offline on constrained hardware without SLM weights.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from schema import (
    AnalyzerOutput,
    DetectedTactic,
    GBNF_GRAMMAR,
    REALITY_CHECK_FACTS,
    RECOMMENDED_STEPS,
    SCHEMA_PROMPT_TEMPLATE,
)
from stage1_acoustic import SpeakerSegment, Stage1Output
from stage3_triage import TACTIC_MARKERS, TriageResult


def format_timestamp(start_s: float, end_s: float) -> str:
    def _fmt(sec: float) -> str:
        s = max(0, int(round(sec)))
        return f"{s // 60:02d}:{s % 60:02d}"

    return f"{_fmt(start_s)} - {_fmt(end_s)}"


def find_quote_and_timestamp(
    segments: List[SpeakerSegment],
    lines: List[str],
    keywords: List[str],
    used: set,
) -> Tuple[str, str]:
    """Bind a tactic to the best matching transcript quote and segment timestamp."""
    # Prefer matching directly against speaker segments so timestamps are exact.
    for seg in segments:
        if not seg.text:
            continue
        formatted = f"{seg.speaker}: {seg.text}"
        low = formatted.lower()
        if any(k in low for k in keywords) and formatted not in used:
            return formatted, format_timestamp(seg.start, seg.end)

    for idx, line in enumerate(lines):
        low = line.lower()
        if any(k in low for k in keywords) and line not in used:
            ts = (
                format_timestamp(segments[idx].start, segments[idx].end)
                if idx < len(segments)
                else "00:00 - 00:30"
            )
            return line, ts

    for idx, line in enumerate(lines):
        if ":" in line and line not in used:
            ts = (
                format_timestamp(segments[idx].start, segments[idx].end)
                if idx < len(segments)
                else "00:00 - 00:30"
            )
            return line, ts

    if segments:
        return (
            f"{segments[0].speaker}: {segments[0].text}".strip(": "),
            format_timestamp(segments[0].start, segments[0].end),
        )
    return (lines[0] if lines and lines[0] else "No speech detected."), "00:00 - 00:00"


TACTIC_KEY_TO_INFO = {
    "TACTIC_AUTHORITY_IMPERSONATION": (
        "Authority Impersonation",
        TACTIC_MARKERS["TACTIC_AUTHORITY_IMPERSONATION"],
    ),
    "TACTIC_ARTIFICIAL_URGENCY": (
        "Artificial Urgency & Scarcity",
        TACTIC_MARKERS["TACTIC_ARTIFICIAL_URGENCY"],
    ),
    "TACTIC_OTP_FINANCIAL_EXTRACTION": (
        "Technical / Financial Extraction",
        TACTIC_MARKERS["TACTIC_OTP_FINANCIAL_EXTRACTION"],
    ),
    "TACTIC_PSYCHOLOGICAL_MANIPULATION": (
        "Coercive Isolation",
        TACTIC_MARKERS["TACTIC_PSYCHOLOGICAL_MANIPULATION"],
    ),
    "TACTIC_RECIPROCITY": (
        "Reciprocity & Good Cop / Bad Cop",
        TACTIC_MARKERS["TACTIC_RECIPROCITY"],
    ),
}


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

    def _try_load_slm(self) -> None:
        if self._model is not None or self.slm_backend != "llama_cpp" or not self.model_path:
            return
        try:
            from llama_cpp import Llama  # type: ignore

            self._model = Llama(model_path=self.model_path, n_ctx=2048, verbose=False)
        except Exception:
            self._model = None

    def _explain_with_slm(
        self,
        triage: TriageResult,
        stage1: Stage1Output,
        deepfake_score: Optional[float],
    ) -> Optional[AnalyzerOutput]:
        self._try_load_slm()
        if self._model is None:
            return None
        try:
            from llama_cpp import LlamaGrammar  # type: ignore

            prompt = self.build_system_prompt(
                transcript=triage.sanitized_transcript,
                prosody=f"overall_urgency={stage1.overall_urgency}",
                triage_tags=", ".join(
                    f"{k}={v}" for k, v in triage.tactic_scores.items() if v >= 0.3
                ),
                deepfake_score=deepfake_score,
            )
            grammar = LlamaGrammar.from_string(GBNF_GRAMMAR) if self.use_grammar else None
            resp = self._model(
                prompt,
                max_tokens=768,
                temperature=0.1,
                grammar=grammar,
            )
            raw_text = resp["choices"][0]["text"].strip()
            return AnalyzerOutput.model_validate_json(raw_text)
        except Exception:
            return None

    def explain(
        self,
        triage: TriageResult,
        stage1: Stage1Output,
        deepfake_score: Optional[float] = None,
        deepfake_verdict: Optional[str] = None,
    ) -> AnalyzerOutput:
        if self.slm_backend == "llama_cpp" and self.model_path:
            slm_out = self._explain_with_slm(triage, stage1, deepfake_score)
            if slm_out is not None:
                return slm_out

        transcript = triage.sanitized_transcript
        tactic_scores = triage.tactic_scores
        overall_risk = triage.overall_risk
        escalate = triage.escalate

        tactics_detected: List[DetectedTactic] = []
        lines = [ln for ln in transcript.split("\n") if ln.strip()]
        used_quotes: set[str] = set()

        for key, (tactic, keywords) in TACTIC_KEY_TO_INFO.items():
            conf = tactic_scores.get(key, 0.0)
            if conf < 0.30:
                continue
            quote, ts = find_quote_and_timestamp(
                stage1.segments, lines, keywords, used_quotes
            )
            used_quotes.add(quote)
            explanation = self._explain_tactic(tactic, quote)
            tactics_detected.append(
                DetectedTactic(
                    tactic=tactic,  # type: ignore[arg-type]
                    confidence=round(conf, 3),
                    timestamp=ts,
                    exact_quote=quote,
                    psychological_explanation=explanation,
                )
            )

        if (
            deepfake_verdict == "synthetic"
            or tactic_scores.get("TACTIC_DEEPFAKE", 0.0) >= 0.70
        ):
            df_conf = round(
                float(deepfake_score if deepfake_score is not None else tactic_scores.get("TACTIC_DEEPFAKE", 0.8)),
                3,
            )
            caller_seg = stage1.caller_segments[0] if stage1.caller_segments else None
            ts = (
                format_timestamp(caller_seg.start, caller_seg.end)
                if caller_seg
                else "00:00 - 00:04"
            )
            quote = (
                f"{caller_seg.speaker}: {caller_seg.text}".strip(": ")
                if caller_seg and caller_seg.text
                else "[Caller acoustic segment]"
            )
            tactics_detected.append(
                DetectedTactic(
                    tactic="AI Voice Clone / Deepfake",
                    confidence=min(max(df_conf, 0.0), 1.0),
                    timestamp=ts,
                    exact_quote=quote,
                    psychological_explanation=self._explain_tactic(
                        "AI Voice Clone / Deepfake", quote
                    ),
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

    def _verdict(
        self, risk_score: int, tactics: List[DetectedTactic], deepfake: Optional[str]
    ) -> str:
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
