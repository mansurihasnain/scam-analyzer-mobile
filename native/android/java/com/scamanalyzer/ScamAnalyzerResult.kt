package com.scamanalyzer

data class ScamAnalyzerResult(
    val overallRiskScore: Int,
    val threatVerdict: String,
    val phase: String, // "fast_path" or "deep_path"
    val escalated: Boolean,
    val deepfakeVerdict: String?,
    val deepfakeScore: Double?,
    val tactics: List<Tactic>,
    val realityChecks: List<String>,
    val verificationSteps: List<String>,
    val rawJson: String
)

data class Tactic(
    val tactic: String,
    val confidence: Double,
    val timestamp: String,
    val exactQuote: String,
    val psychologicalExplanation: String
)
