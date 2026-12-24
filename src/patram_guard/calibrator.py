"""Risk calibration, tri-state triage routing, and risk-coverage metrics (AURC)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from patram_guard.schemas import CheckResult, Decision, InvoiceData, QualityReport, SignalBreakdown


@dataclass(frozen=True)
class RiskWeights:
    quality: float = 0.12
    agreement: float = 0.40
    rules: float = 0.38
    logprob: float = 0.10


DEFAULT_WEIGHTS = RiskWeights()


def logprob_to_risk(mean_logprob: float | None, min_logprob: float | None) -> float:
    """Convert token logprobs into a normalized [0, 1] uncertainty score."""
    if mean_logprob is None:
        return 0.0
    # Convert mean logprob to mean probability; typical confident tokens sit > -0.15
    mean_prob = math.exp(max(-10.0, min(0.0, mean_logprob)))
    risk = max(0.0, min(1.0, 1.0 - mean_prob))
    if min_logprob is not None and min_logprob < -1.5:
        risk = min(1.0, risk + 0.25)
    return round(risk, 4)


def score_signals(
    quality: QualityReport,
    agreement_score: float,
    checks: list[CheckResult],
    *,
    mean_logprob: float | None = None,
    min_logprob: float | None = None,
    crop_applied: bool = False,
    crop_improved: bool = False,
    weights: RiskWeights = DEFAULT_WEIGHTS,
) -> SignalBreakdown:
    """Aggregate independent trust signals into a calibrated [0, 1] risk score."""
    # Quality risk
    q_risk = 0.0
    if quality.is_blurry:
        q_risk += 0.45
    if quality.is_skewed:
        q_risk += 0.30
    if quality.is_low_contrast:
        q_risk += 0.25
    q_risk = min(1.0, q_risk)

    # Disagreement risk
    a_risk = max(0.0, min(1.0, 1.0 - agreement_score))

    # Deterministic rule risk (critical failures carry heavy penalty)
    critical_fails = [
        c for c in checks if not c.passed and c.severity == "critical" and c.name != "prompt_injection_firewall"
    ]
    warn_fails = [c for c in checks if not c.passed and c.severity == "warn"]
    r_risk = min(1.0, 0.70 * len(critical_fails) + 0.25 * len(warn_fails))

    # Injection firewall risk (hard fail)
    inj_check = next((c for c in checks if c.name == "prompt_injection_firewall"), None)
    inj_risk = 1.0 if (inj_check is not None and not inj_check.passed) else 0.0

    # Logprob risk
    lp_risk = logprob_to_risk(mean_logprob, min_logprob)

    weighted = (
        weights.quality * q_risk
        + weights.agreement * a_risk
        + weights.rules * r_risk
        + weights.logprob * lp_risk
    )
    if inj_risk > 0:
        weighted = 1.0
    # Slight risk discount only if crop-and-reread genuinely restored agreement and passed rules
    if crop_improved and not critical_fails and inj_risk == 0:
        weighted = max(0.0, weighted - 0.08)

    total = round(min(1.0, max(0.0, weighted)), 4)

    return SignalBreakdown(
        quality_risk=round(q_risk, 4),
        agreement_risk=round(a_risk, 4),
        rule_risk=round(r_risk, 4),
        logprob_risk=round(lp_risk, 4),
        injection_risk=inj_risk,
        crop_recovery_applied=crop_applied,
        crop_improved_agreement=crop_improved,
        pass_a_vs_b_agreement=round(agreement_score, 4),
        mean_token_logprob=round(mean_logprob, 4) if mean_logprob is not None else None,
        min_token_logprob=round(min_logprob, 4) if min_logprob is not None else None,
        total_risk_score=total,
    )


def route_decision(
    extracted: InvoiceData,
    checks: list[CheckResult],
    signals: SignalBreakdown,
    *,
    risk_threshold: float = 0.25,
    mode: str = "full",
) -> tuple[Decision, list[str]]:
    """Route a document to `accept`, `send for review`, or `abstain`."""
    reasons: list[str] = []

    if mode == "raw":
        return Decision.ACCEPT, ["raw_baseline_always_accept"]

    if extracted.abstained:
        reasons.append(extracted.abstention_reason or "Patram 1.5 natively abstained")
        return Decision.ABSTAIN, reasons

    if mode == "native_abstain":
        if extracted.total_amount is None:
            return Decision.ABSTAIN, ["Missing total_amount"]
        return Decision.ACCEPT, ["native_abstention_clear"]

    # Hard Zero-Trust gates (cannot be overridden by low average risk score)
    inj_check = next((c for c in checks if c.name == "prompt_injection_firewall"), None)
    if inj_check is not None and not inj_check.passed:
        reasons.append(inj_check.message)
        return Decision.SEND_FOR_REVIEW, reasons

    missing_check = next((c for c in checks if c.name == "required_fields"), None)
    if missing_check is not None and not missing_check.passed:
        reasons.append(missing_check.message)
        return Decision.ABSTAIN, reasons

    critical_failures = [c for c in checks if not c.passed and c.severity == "critical"]
    if critical_failures:
        for cf in critical_failures:
            reasons.append(cf.message)
        return Decision.SEND_FOR_REVIEW, reasons

    if signals.total_risk_score > risk_threshold:
        reasons.append(
            f"Calibrated risk score {signals.total_risk_score:.3f} exceeds threshold {risk_threshold:.3f}"
        )
        for c in checks:
            if not c.passed:
                reasons.append(c.message)
        return Decision.SEND_FOR_REVIEW, reasons

    reasons.append(f"All checks passed (risk={signals.total_risk_score:.3f} <= {risk_threshold:.3f})")
    return Decision.ACCEPT, reasons


def compute_risk_coverage_curve(
    risk_scores: Iterable[float],
    is_correct: Iterable[bool],
) -> dict[str, list[float] | float]:
    """Compute sorted risk-coverage curve and Area Under Risk-Coverage Curve (AURC).

    Lower AURC is better (0.0 = perfect selective prediction).
    """
    pairs = sorted(zip(risk_scores, is_correct), key=lambda x: x[0])
    n = len(pairs)
    if n == 0:
        return {"coverage": [], "risk": [], "selective_accuracy": [], "thresholds": [], "aurc": 1.0}

    coverages: list[float] = []
    risks: list[float] = []
    sel_accs: list[float] = []
    thresholds: list[float] = []
    correct_so_far = 0

    for i, (r, ok) in enumerate(pairs, start=1):
        correct_so_far += int(bool(ok))
        cov = i / n
        acc = correct_so_far / i
        coverages.append(round(cov, 4))
        sel_accs.append(round(acc, 4))
        risks.append(round(1.0 - acc, 4))
        thresholds.append(round(float(r), 4))

    # Trapezoidal integral of selective risk over coverage [0, 1]
    aurc = 0.0
    prev_c = 0.0
    prev_r = risks[0]
    for c, r in zip(coverages, risks):
        aurc += 0.5 * (prev_r + r) * (c - prev_c)
        prev_c, prev_r = c, r

    return {
        "coverage": coverages,
        "risk": risks,
        "selective_accuracy": sel_accs,
        "thresholds": thresholds,
        "aurc": round(aurc, 4),
    }


def find_optimal_threshold(
    risk_scores: Iterable[float],
    is_correct: Iterable[bool],
    *,
    min_selective_accuracy: float = 0.95,
) -> float:
    """Pick the highest risk threshold that maintains >= target selective accuracy on val."""
    curve = compute_risk_coverage_curve(risk_scores, is_correct)
    thresholds = curve["thresholds"]
    sel_accs = curve["selective_accuracy"]
    assert isinstance(thresholds, list) and isinstance(sel_accs, list)

    best_t = 0.0
    for t, acc in zip(thresholds, sel_accs):
        if acc >= min_selective_accuracy:
            best_t = float(t)
    return round(best_t, 4)
