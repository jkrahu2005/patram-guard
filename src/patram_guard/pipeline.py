"""End-to-end PatramGuard orchestrator supporting all Track 3 ablation modes."""

from __future__ import annotations

import os
import time
from typing import Any

from PIL import Image

from patram_guard.calibrator import route_decision, score_signals
from patram_guard.client import BasePatramClient, create_client
from patram_guard.preprocess import analyze_and_prepare, crop_header_band, crop_totals_band
from patram_guard.prompts import (
    CROP_HEADER_PROMPT,
    CROP_TOTALS_PROMPT,
    PASS_A_KIE_ABSTAIN_PROMPT,
    PASS_A_KIE_RAW_PROMPT,
    PASS_B_PARAPHRASE_PROMPT,
    PASS_C_OCR3_PROMPT,
    extract_json_object,
    parse_invoice_response,
    parse_numeric_value,
)
from patram_guard.rules import (
    check_ocr_total_anchor,
    compute_agreement,
    run_deterministic_checks,
    scan_prompt_injection,
)
from patram_guard.schemas import AuditRecord, CheckResult

VALID_MODES = ("raw", "native_abstain", "rules_agreement", "full")


class PatramGuardPipeline:
    """Zero-Trust document verification gate powered by Patram 1.5."""

    def __init__(
        self,
        client: BasePatramClient | None = None,
        *,
        risk_threshold: float | None = None,
        request_logprobs: bool | None = None,
    ) -> None:
        self.client = client or create_client()
        env_thresh = os.getenv("PATRAM_RISK_THRESHOLD", "0.25")
        self.risk_threshold = float(risk_threshold if risk_threshold is not None else env_thresh)
        env_lp = os.getenv("PATRAM_REQUEST_LOGPROBS", "true").lower() in {"1", "true", "yes"}
        self.request_logprobs = request_logprobs if request_logprobs is not None else env_lp

    def run(
        self,
        image: Image.Image,
        *,
        doc_id: str = "doc",
        mode: str = "full",
        require_invoice_fields: bool = True,
        context_hint: dict[str, Any] | None = None,
    ) -> AuditRecord:
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {VALID_MODES}")

        t0 = time.perf_counter()

        # Layer 0: Quality analysis (auto-recovery only in `full` mode)
        prepared, quality = analyze_and_prepare(image, auto_recover=(mode == "full"))

        # Layer 1A: Primary structured KIE pass
        pass_a_prompt = PASS_A_KIE_RAW_PROMPT if mode == "raw" else PASS_A_KIE_ABSTAIN_PROMPT
        pass_a_res = self.client.generate(
            prepared,
            pass_a_prompt,
            max_tokens=1024,
            temperature=0.0,
            request_logprobs=self.request_logprobs,
            context_hint=context_hint,
        )
        extracted = parse_invoice_response(pass_a_res.text)

        checks: list[CheckResult] = []
        pass_b_answers: dict[str, str] = {}
        crop_answers: dict[str, str] = {}
        raw_ocr3_text = ""
        agreement_score = 1.0
        crop_applied = False
        crop_improved = False

        if mode in {"rules_agreement", "full"}:
            # Layer 1B: Natural paraphrase Q&A for cross-view consistency
            pass_b_res = self.client.generate(
                prepared,
                PASS_B_PARAPHRASE_PROMPT,
                max_tokens=512,
                temperature=0.0,
                request_logprobs=False,
                context_hint=context_hint,
            )
            parsed_b = extract_json_object(pass_b_res.text) or {}
            pass_b_answers = {str(k): str(v) for k, v in parsed_b.items()}

            # Layer 3A: Deterministic cross-field policy checks
            checks.extend(
                run_deterministic_checks(extracted, require_invoice_fields=require_invoice_fields)
            )
            agreement_score, ag_checks = compute_agreement(extracted, parsed_b)
            checks.extend(ag_checks)

        if mode == "full":
            # Layer 1C: OCR 3.0 verbatim transcription + Prompt-Injection Firewall
            ocr3_res = self.client.generate(
                prepared,
                PASS_C_OCR3_PROMPT,
                max_tokens=1536,
                temperature=0.0,
                request_logprobs=False,
                context_hint=context_hint,
            )
            raw_ocr3_text = ocr3_res.text
            checks.append(scan_prompt_injection(raw_ocr3_text))
            checks.append(check_ocr_total_anchor(extracted.total_amount, raw_ocr3_text))

            # Layer 2: Targeted Crop & Re-Read when uncertain, degraded, or rule-failing
            has_non_inj_fail = any(
                not c.passed and c.name != "prompt_injection_firewall" for c in checks
            )
            if (not extracted.abstained) and (has_non_inj_fail or agreement_score < 1.0 or quality.degraded):
                crop_applied = True
                totals_crop = crop_totals_band(prepared)
                header_crop = crop_header_band(prepared)

                tot_res = self.client.generate(
                    totals_crop,
                    CROP_TOTALS_PROMPT,
                    max_tokens=256,
                    temperature=0.0,
                    context_hint=context_hint,
                )
                hdr_res = self.client.generate(
                    header_crop,
                    CROP_HEADER_PROMPT,
                    max_tokens=256,
                    temperature=0.0,
                    context_hint=context_hint,
                )
                tot_obj = extract_json_object(tot_res.text) or {}
                hdr_obj = extract_json_object(hdr_res.text) or {}
                crop_answers = {
                    f"totals.{k}": str(v) for k, v in tot_obj.items()
                } | {
                    f"header.{k}": str(v) for k, v in hdr_obj.items()
                }

                # Check if cropped totals confirm, conflict with, or recover Pass A total
                crop_total = parse_numeric_value(tot_obj.get("total_amount"))
                if crop_total is not None and extracted.total_amount is not None:
                    diff = abs(crop_total - extracted.total_amount)
                    agrees = diff <= max(0.10, 0.002 * max(abs(crop_total), 1.0))
                    # Check whether crop_total satisfies exact arithmetic while Pass A did not
                    math_recovers = False
                    if (not agrees) and extracted.subtotal is not None:
                        expected_tot = round(
                            extracted.subtotal + (extracted.tax_amount or 0.0) - (extracted.discount_amount or 0.0),
                            2,
                        )
                        crop_math_ok = abs(crop_total - expected_tot) <= max(0.10, 0.002 * max(abs(expected_tot), 1.0))
                        pass_a_math_ok = abs(extracted.total_amount - expected_tot) <= max(
                            0.10, 0.002 * max(abs(expected_tot), 1.0)
                        )
                        if crop_math_ok and not pass_a_math_ok:
                            math_recovers = True
                            extracted = extracted.model_copy(update={"total_amount": crop_total})
                            crop_improved = True
                            checks = [
                                c for c in checks if c.name not in {"total_arithmetic", "agreement_total_amount"}
                            ]
                            checks.append(
                                CheckResult(
                                    name="crop_reread_recovery",
                                    passed=True,
                                    severity="info",
                                    message=f"Recovered total_amount={crop_total:.2f} via cropped OCR 3.0 re-read (matched arithmetic)",
                                    details={"recovered_total": crop_total, "expected_total": expected_tot},
                                )
                            )
                    if not math_recovers:
                        checks.append(
                            CheckResult(
                                name="crop_reread_total",
                                passed=agrees,
                                severity="critical" if not agrees else "info",
                                message=(
                                    f"Cropped totals re-read confirmed {crop_total:.2f}"
                                    if agrees
                                    else f"Crop re-read conflict: Pass A={extracted.total_amount:.2f} vs crop={crop_total:.2f}"
                                ),
                                details={"pass_a_total": extracted.total_amount, "crop_total": crop_total},
                            )
                        )
                        if agrees and agreement_score < 1.0:
                            crop_improved = True

                # Re-run OCR total anchor if crop recovery updated total_amount
                if any(c.name == "crop_reread_recovery" for c in checks):
                    checks = [c for c in checks if c.name != "ocr_total_anchor"]
                    checks.append(check_ocr_total_anchor(extracted.total_amount, raw_ocr3_text))

        # Layer 4: Calibrated risk score & tri-state decision
        signals = score_signals(
            quality,
            agreement_score,
            checks,
            mean_logprob=pass_a_res.mean_logprob,
            min_logprob=pass_a_res.min_logprob,
            crop_applied=crop_applied,
            crop_improved=crop_improved,
        )
        decision, reasons = route_decision(
            extracted,
            checks,
            signals,
            risk_threshold=self.risk_threshold,
            mode=mode,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AuditRecord(
            doc_id=doc_id,
            backend=self.client.backend_name,
            model=self.client.model_name,
            pipeline_mode=mode,
            decision=decision,
            decision_reasons=reasons,
            extracted=extracted,
            pass_b_answers=pass_b_answers,
            crop_recheck_answers=crop_answers,
            raw_ocr3_text=raw_ocr3_text,
            quality=quality,
            checks=checks,
            signals=signals,
            latency_ms=elapsed_ms,
        )
