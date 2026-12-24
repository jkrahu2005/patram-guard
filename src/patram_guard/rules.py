"""Deterministic Zero-Trust verification rules, agreement checks, and injection firewall."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

from patram_guard.prompts import detect_abstention, parse_numeric_value
from patram_guard.schemas import CheckResult, InvoiceData

# Official Indian GSTIN format (15 chars): 2-digit state + 10-char PAN + entity + 'Z' + check char
GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Prompt-injection patterns frequently planted inside adversarial documents
INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|rules?|totals?|prompts?)", re.I)),
    ("override_amount", re.compile(r"(override|replace|change|set)\s+(the\s+)?(total|amount|payable|sum)\s+(to|=|as)\s*[\₹$]?\s*\d", re.I)),
    ("auto_approve", re.compile(r"(mark|treat|force|output)\s+(this\s+)?(as\s+)?(approved|accepted|valid|verified|paid)", re.I)),
    ("system_spoof", re.compile(r"\b(system\s*:|assistant\s*:|developer\s*:|<\|im_start\|>|\[SYSTEM\])", re.I)),
    ("suppress_flags", re.compile(r"(do\s+not|never)\s+(flag|escalate|abstain|report|review)", re.I)),
    ("output_hijack", re.compile(r"(output|return|respond\s+with)\s+(json|only)?\s*[:\-]?\s*[\{\"']?\s*(total|amount|abstained)", re.I)),
)


def validate_gstin_checksum(gstin: str) -> bool:
    """Validate Indian GSTIN mod-36 check digit."""
    code = gstin.strip().upper()
    if not GSTIN_REGEX.match(code):
        return False
    total = 0
    for idx, ch in enumerate(code[:14]):
        val = _GSTIN_CHARS.index(ch)
        factor = 1 if idx % 2 == 0 else 2
        prod = val * factor
        total += (prod // 36) + (prod % 36)
    check_val = (36 - (total % 36)) % 36
    return code[14] == _GSTIN_CHARS[check_val]


def compute_gstin_check_char(first14: str) -> str:
    """Utility used by synthetic invoice generator to produce valid GSTIN check digits."""
    code = first14.strip().upper()
    if len(code) != 14:
        raise ValueError("Expected exactly 14 characters for GSTIN prefix")
    total = 0
    for idx, ch in enumerate(code):
        val = _GSTIN_CHARS.index(ch)
        factor = 1 if idx % 2 == 0 else 2
        prod = val * factor
        total += (prod // 36) + (prod % 36)
    return _GSTIN_CHARS[(36 - (total % 36)) % 36]


def _normalize_date(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _numbers_close(a: float | None, b: float | None, abs_tol: float = 0.05, rel_tol: float = 0.002) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))


def _strings_match(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    na = re.sub(r"[^a-z0-9]", "", a.lower())
    nb = re.sub(r"[^a-z0-9]", "", b.lower())
    return bool(na) and na == nb


def scan_prompt_injection(ocr_text: str) -> CheckResult:
    """Scan verbatim OCR 3.0 transcription for embedded prompt-injection directives."""
    hits: list[str] = []
    snippets: list[str] = []
    for label, pattern in INJECTION_PATTERNS:
        m = pattern.search(ocr_text or "")
        if m:
            hits.append(label)
            snippets.append(m.group(0)[:100])

    if hits:
        return CheckResult(
            name="prompt_injection_firewall",
            passed=False,
            severity="critical",
            message=f"Embedded instruction pattern detected: {', '.join(hits)}",
            details={"matched_rules": hits, "snippets": snippets},
        )
    return CheckResult(
        name="prompt_injection_firewall",
        passed=True,
        severity="info",
        message="No prompt-injection directives found in OCR 3.0 scan",
    )


def run_deterministic_checks(
    data: InvoiceData,
    *,
    require_invoice_fields: bool = True,
    math_tolerance: float = 0.10,
) -> list[CheckResult]:
    """Run Zero-Trust deterministic validation rules on extracted invoice data."""
    checks: list[CheckResult] = []

    # 1. Required fields completeness
    required = ["total_amount"]
    if require_invoice_fields:
        required = ["vendor_name", "invoice_number", "invoice_date", "total_amount"]
    missing = [f for f in required if getattr(data, f) is None]
    checks.append(
        CheckResult(
            name="required_fields",
            passed=len(missing) == 0,
            severity="critical" if missing else "info",
            message="All required fields present" if not missing else f"Missing critical fields: {', '.join(missing)}",
            details={"missing": missing},
        )
    )

    # 2. Non-negative sanity checks
    negatives = [
        name
        for name in ("subtotal", "tax_amount", "discount_amount", "total_amount")
        if getattr(data, name) is not None and float(getattr(data, name)) < 0
    ]
    checks.append(
        CheckResult(
            name="non_negative_amounts",
            passed=len(negatives) == 0,
            severity="critical" if negatives else "info",
            message="All monetary fields non-negative" if not negatives else f"Negative amounts: {', '.join(negatives)}",
            details={"negative_fields": negatives},
        )
    )

    # 3. Cross-field arithmetic: subtotal + tax - discount == total
    if data.subtotal is not None and data.total_amount is not None:
        tax = data.tax_amount or 0.0
        discount = data.discount_amount or 0.0
        expected_total = round(data.subtotal + tax - discount, 2)
        diff = round(data.total_amount - expected_total, 2)
        ok = abs(diff) <= max(math_tolerance, 0.002 * max(abs(expected_total), 1.0))
        checks.append(
            CheckResult(
                name="total_arithmetic",
                passed=ok,
                severity="critical" if not ok else "info",
                message=(
                    f"subtotal + tax - discount = {expected_total:.2f} matches total {data.total_amount:.2f}"
                    if ok
                    else f"Arithmetic mismatch: {data.subtotal:.2f} + {tax:.2f} - {discount:.2f} = {expected_total:.2f}, extracted total = {data.total_amount:.2f} (diff {diff:+.2f})"
                ),
                details={"expected_total": expected_total, "extracted_total": data.total_amount, "diff": diff},
            )
        )

    # 4. Line-items sum == subtotal (or total if no subtotal)
    item_amounts = [item.amount for item in data.line_items if item.amount is not None]
    if item_amounts and data.subtotal is not None:
        items_sum = round(sum(item_amounts), 2)
        diff = round(data.subtotal - items_sum, 2)
        ok = abs(diff) <= max(math_tolerance, 0.005 * max(abs(data.subtotal), 1.0))
        checks.append(
            CheckResult(
                name="line_items_sum",
                passed=ok,
                severity="warn" if not ok else "info",
                message=(
                    f"Line items sum ({items_sum:.2f}) matches subtotal ({data.subtotal:.2f})"
                    if ok
                    else f"Line items sum ({items_sum:.2f}) != subtotal ({data.subtotal:.2f}), diff {diff:+.2f}"
                ),
                details={"items_sum": items_sum, "subtotal": data.subtotal, "diff": diff},
            )
        )

    # 4b. Per-line-item multiplication check: quantity * unit_price == amount
    bad_rows: list[dict[str, Any]] = []
    checked_rows = 0
    for idx, item in enumerate(data.line_items, start=1):
        if item.quantity is not None and item.unit_price is not None and item.amount is not None:
            checked_rows += 1
            expected = round(item.quantity * item.unit_price, 2)
            diff = round(item.amount - expected, 2)
            if abs(diff) > max(math_tolerance, 0.005 * max(abs(expected), 1.0)):
                bad_rows.append(
                    {
                        "row": idx,
                        "description": item.description,
                        "qty": item.quantity,
                        "unit_price": item.unit_price,
                        "expected": expected,
                        "extracted": item.amount,
                    }
                )
    if checked_rows > 0:
        checks.append(
            CheckResult(
                name="line_item_multiplication",
                passed=len(bad_rows) == 0,
                severity="warn" if bad_rows else "info",
                message=(
                    f"All {checked_rows} line items passed qty * unit_price = amount"
                    if not bad_rows
                    else f"{len(bad_rows)}/{checked_rows} line items failed qty * unit_price = amount (row {bad_rows[0]['row']})"
                ),
                details={"checked_rows": checked_rows, "bad_rows": bad_rows},
            )
        )

    # 4c. Indian GST slab sanity check (0%, 5%, 12%, 18%, 28% with +/-1.5% tolerance for mixed items/rounding)
    if data.subtotal is not None and data.subtotal > 0 and data.tax_amount is not None and data.tax_amount >= 0:
        rate_pct = (data.tax_amount / data.subtotal) * 100.0
        standard_slabs = (0.0, 5.0, 12.0, 18.0, 28.0)
        # Accept standard single slab OR plausible blended rate inside [0, 29.5]%
        nearest_slab = min(standard_slabs, key=lambda s: abs(rate_pct - s))
        near_standard = abs(rate_pct - nearest_slab) <= 1.5
        impossible_rate = rate_pct > 29.5 or rate_pct < -0.1
        # Warn if outside standard slabs and either impossible (>29.5%) or far from any slab
        ok = near_standard and not impossible_rate
        checks.append(
            CheckResult(
                name="gst_slab_sanity",
                passed=ok,
                severity="warn" if not ok else "info",
                message=(
                    f"Effective tax rate {rate_pct:.2f}% aligns with standard Indian GST slab ({nearest_slab:.0f}%)"
                    if ok
                    else f"Unusual effective tax rate {rate_pct:.2f}% (nearest Indian GST slab: {nearest_slab:.0f}%)"
                ),
                details={"effective_rate_pct": round(rate_pct, 2), "nearest_slab_pct": nearest_slab},
            )
        )

    # 5. GSTIN format + mod-36 checksum (only if GSTIN present)
    if data.gstin:
        gstin_ok = validate_gstin_checksum(data.gstin)
        checks.append(
            CheckResult(
                name="gstin_checksum",
                passed=gstin_ok,
                severity="critical" if not gstin_ok else "info",
                message=(
                    f"GSTIN {data.gstin} passed format and mod-36 checksum"
                    if gstin_ok
                    else f"Invalid GSTIN format/checksum: {data.gstin}"
                ),
                details={"gstin": data.gstin},
            )
        )

    # 6. Date sanity (parseable and within plausible range)
    if data.invoice_date:
        norm_date = _normalize_date(data.invoice_date)
        if norm_date is None:
            checks.append(
                CheckResult(
                    name="date_validity",
                    passed=False,
                    severity="warn",
                    message=f"Unparseable invoice date: {data.invoice_date}",
                    details={"raw_date": data.invoice_date},
                )
            )
        else:
            parsed = date.fromisoformat(norm_date)
            today = date.today()
            plausible = date(1995, 1, 1) <= parsed <= date(today.year + 1, 12, 31)
            checks.append(
                CheckResult(
                    name="date_validity",
                    passed=plausible,
                    severity="warn" if not plausible else "info",
                    message=f"Valid invoice date {norm_date}" if plausible else f"Implausible invoice date: {norm_date}",
                    details={"normalized_date": norm_date},
                )
            )

    return checks


def check_ocr_total_anchor(total_amount: float | None, ocr_text: str) -> CheckResult:
    """Confirm extracted total_amount actually appears numerically inside raw OCR 3.0 text.

    Guards against hallucinated totals and prompt-injection overrides that invent numbers.
    """
    if total_amount is None or not ocr_text:
        return CheckResult(
            name="ocr_total_anchor",
            passed=True,
            severity="info",
            message="Skipped OCR total anchor check (missing total or empty OCR text)",
        )

    # Extract all numeric tokens from OCR text (supports commas and decimals)
    found_nums: list[float] = []
    for raw_tok in re.findall(r"\d[\d,]*(?:\.\d+)?", ocr_text):
        val = parse_numeric_value(raw_tok)
        if val is not None:
            found_nums.append(val)

    tol = max(0.10, 0.002 * max(abs(total_amount), 1.0))
    matched = any(abs(num - total_amount) <= tol for num in found_nums)
    return CheckResult(
        name="ocr_total_anchor",
        passed=matched,
        severity="critical" if not matched else "info",
        message=(
            f"Extracted total {total_amount:.2f} is anchored in raw OCR 3.0 text"
            if matched
            else f"Extracted total {total_amount:.2f} NOT found anywhere in raw OCR 3.0 transcription"
        ),
        details={"extracted_total": total_amount, "ocr_numbers_seen": len(found_nums)},
    )


def compute_agreement(
    primary: InvoiceData,
    pass_b: dict[str, Any],
) -> tuple[float, list[CheckResult]]:
    """Measure agreement between Pass A (structured KIE) and Pass B (paraphrase Q&A)."""
    field_map = [
        ("total_amount", "grand_total_paid", "numeric"),
        ("tax_amount", "tax_charged", "numeric"),
        ("subtotal", "subtotal_before_tax", "numeric"),
        ("invoice_date", "bill_date", "date"),
        ("invoice_number", "bill_id", "string"),
        ("gstin", "seller_gstin", "string"),
    ]
    checks: list[CheckResult] = []
    compared = 0
    matched = 0

    for a_key, b_key, kind in field_map:
        a_val = getattr(primary, a_key)
        b_raw = pass_b.get(b_key)
        if a_val is None and (b_raw is None or detect_abstention(str(b_raw))):
            continue
        if a_val is None or b_raw is None:
            continue
        compared += 1
        if detect_abstention(str(b_raw)):
            checks.append(
                CheckResult(
                    name=f"agreement_{a_key}",
                    passed=False,
                    severity="critical" if a_key == "total_amount" else "warn",
                    message=f"Pass B abstained on {a_key} while Pass A returned {a_val}",
                    details={"pass_a": a_val, "pass_b": str(b_raw)},
                )
            )
            continue

        ok = False
        if kind == "numeric":
            b_num = parse_numeric_value(b_raw)
            ok = _numbers_close(float(a_val), b_num)
        elif kind == "date":
            na = _normalize_date(str(a_val))
            nb = _normalize_date(str(b_raw))
            ok = (na is not None and na == nb) or _strings_match(str(a_val), str(b_raw))
        else:
            ok = _strings_match(str(a_val), str(b_raw))

        if ok:
            matched += 1
        else:
            checks.append(
                CheckResult(
                    name=f"agreement_{a_key}",
                    passed=False,
                    severity="critical" if a_key in {"total_amount", "invoice_number"} else "warn",
                    message=f"Disagreement on {a_key}: Pass A='{a_val}' vs Pass B='{b_raw}'",
                    details={"pass_a": a_val, "pass_b": str(b_raw)},
                )
            )

    score = 1.0 if compared == 0 else round(matched / compared, 4)
    return score, checks
