"""Strict schemas for PatramGuard extraction, verification, and audit trails."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Decision(str, Enum):
    """Track 3 required tri-state triage output."""

    ACCEPT = "accept"
    SEND_FOR_REVIEW = "send for review"
    ABSTAIN = "abstain"


class LineItem(BaseModel):
    description: str | None = None
    quantity: float | None = None
    unit_price: float | None = None
    amount: float | None = None


class InvoiceData(BaseModel):
    """Normalized key-value extraction schema for invoices/receipts."""

    vendor_name: str | None = None
    gstin: str | None = None
    invoice_number: str | None = None
    invoice_date: str | None = None
    currency: str | None = "INR"
    subtotal: float | None = None
    tax_amount: float | None = None
    discount_amount: float | None = 0.0
    total_amount: float | None = None
    line_items: list[LineItem] = Field(default_factory=list)
    abstained: bool = False
    abstention_reason: str | None = None


class QualityReport(BaseModel):
    """Pre-flight image quality signals before VLM inference."""

    width: int
    height: int
    blur_score: float = Field(description="Laplacian variance; lower means blurrier")
    contrast_std: float = Field(description="Grayscale pixel standard deviation")
    skew_angle_deg: float = Field(description="Estimated skew angle in degrees")
    is_blurry: bool = False
    is_low_contrast: bool = False
    is_skewed: bool = False
    degraded: bool = False
    applied_enhancements: list[str] = Field(default_factory=list)


class CheckResult(BaseModel):
    """Single deterministic rule or cross-view check outcome."""

    name: str
    passed: bool
    severity: Literal["info", "warn", "critical"] = "warn"
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class SignalBreakdown(BaseModel):
    """Numeric risk signals consumed by the calibrated triage router."""

    quality_risk: float = 0.0
    agreement_risk: float = 0.0
    rule_risk: float = 0.0
    logprob_risk: float = 0.0
    injection_risk: float = 0.0
    crop_recovery_applied: bool = False
    crop_improved_agreement: bool = False
    pass_a_vs_b_agreement: float = 1.0
    mean_token_logprob: float | None = None
    min_token_logprob: float | None = None
    total_risk_score: float = 0.0


class AuditRecord(BaseModel):
    """Complete, tamper-evident-style JSON audit record for a single document."""

    doc_id: str
    backend: str
    model: str
    pipeline_mode: str = "full"
    decision: Decision
    decision_reasons: list[str] = Field(default_factory=list)
    extracted: InvoiceData
    pass_b_answers: dict[str, str] = Field(default_factory=dict)
    crop_recheck_answers: dict[str, str] = Field(default_factory=dict)
    raw_ocr3_text: str = ""
    quality: QualityReport
    checks: list[CheckResult] = Field(default_factory=list)
    signals: SignalBreakdown
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
