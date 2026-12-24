#!/usr/bin/env python3
"""Generate the strictly 2-page PatramGuard Presentation / Write-up PDF from real eval outputs.

Usage:
    python scripts/build_writeup_pdf.py --results-dir eval_outputs_real --out PatramGuard_Presentation.pdf

Refuses to render mock dry-run results unless --allow-mock is explicitly passed (for layout preview only).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#142D5A")
SLATE = colors.HexColor("#334155")
LIGHT_BG = colors.HexColor("#EEF2F9")
BORDER = colors.HexColor("#CBD5E1")
WARN_RED = colors.HexColor("#991B1B")


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_failures(path: Path, limit: int = 5) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def build_pdf(results_dir: Path, out_path: Path, *, allow_mock: bool = False) -> None:
    suites = {}
    for name in ("synthetic", "cord", "sroie"):
        data = _load_json(results_dir / name / "results.json")
        if data is not None:
            suites[name] = data

    # Fallback if single flat eval_outputs/ directory was passed
    if not suites:
        flat = _load_json(results_dir / "results.json")
        if flat is not None:
            suites[flat.get("suite", "eval")] = flat

    if not suites:
        raise FileNotFoundError(f"No results.json found under {results_dir}")

    for name, data in suites.items():
        if data.get("is_mock_dry_run") and not allow_mock:
            print(
                f"ERROR: {name}/results.json is a MOCK dry-run. Refusing to build final PDF from fake numbers.\n"
                "Run on a real 24 GB+ GPU with --backend vllm first (or pass --allow-mock for layout check only).",
                file=sys.stderr,
            )
            sys.exit(1)

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("PGTitle", parent=styles["Title"], fontSize=18, leading=21, textColor=NAVY, spaceAfter=4, alignment=0)
    s_sub = ParagraphStyle("PGSub", parent=styles["Normal"], fontSize=9.2, leading=12, textColor=SLATE, spaceAfter=8)
    s_h2 = ParagraphStyle("PGH2", parent=styles["Heading2"], fontSize=11, leading=13, textColor=NAVY, spaceBefore=7, spaceAfter=3)
    s_body = ParagraphStyle("PGBody", parent=styles["Normal"], fontSize=8.4, leading=11, textColor=colors.black, spaceAfter=3)
    s_small = ParagraphStyle("PGSmall", parent=styles["Normal"], fontSize=7.4, leading=9.5, textColor=SLATE)
    s_warn = ParagraphStyle("PGWarn", parent=styles["Normal"], fontSize=8, leading=10, textColor=WARN_RED, spaceAfter=4)

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
        title="PatramGuard — Track 3: Zero Silent Errors",
        author="PatramGuard Team",
    )
    story: list[Any] = []
    any_mock = any(d.get("is_mock_dry_run") for d in suites.values())

    # ---------------- PAGE 1 ----------------
    story.append(Paragraph("PatramGuard: Zero-Trust Document Verification Gate", s_title))
    story.append(
        Paragraph(
            "Patram Innovision Hackathon by BharatGen  |  <b>Track 3: Zero silent errors</b>  |  "
            "Model: <b>bharatgenai/Patram1.5-7B</b> (Apache 2.0)  |  Repo: github.com/jkrahu2005/patram-guard",
            s_sub,
        )
    )
    if any_mock:
        story.append(Paragraph("<b>LAYOUT PREVIEW ONLY — CONTAINS MOCK DRY-RUN DATA (NOT REAL MODEL RESULTS).</b>", s_warn))

    story.append(Paragraph("1. Problem Statement & Why Silent Errors Matter", s_h2))
    story.append(
        Paragraph(
            "In high-stakes Indian banking, insurance, and GST workflows, a single <b>silent extraction error</b> "
            "(wrong payable total, misread GSTIN digit, hallucinated blank field, or hidden prompt injection) costs far more "
            "than routing an uncertain document to a human reviewer. PatramGuard wraps <b>Patram 1.5</b> in a calibrated "
            "zero-trust verification gate so every document exits with an auditable status: "
            "<b>accept</b>, <b>send for review</b>, or <b>abstain</b>.",
            s_body,
        )
    )

    story.append(Paragraph("2. Four-Layer Architecture (Going Beyond Basic OCR)", s_h2))
    arch_rows = [
        [Paragraph("<b>Layer</b>", s_small), Paragraph("<b>Mechanism</b>", s_small), Paragraph("<b>Failure Caught / Workaround</b>", s_small)],
        [Paragraph("L0: Pre-flight", s_small), Paragraph("Laplacian blur variance, contrast std, projection skew; conservative deskew & unsharp mask", s_small), Paragraph("Degraded scans recovered & flagged before VLM inference", s_small)],
        [Paragraph("L1: Multi-View<br/>Patram 1.5", s_small), Paragraph("Pass A (JSON KIE + native abstention + logprobs), Pass B (paraphrase Q&A), Pass C (<b>OCR 3.0</b> verbatim quarantine)", s_small), Paragraph("Exposes model uncertainty, cross-prompt drift, and raw hidden text", s_small)],
        [Paragraph("L2: Crop &<br/>Re-Read", s_small), Paragraph("High-res crops of header & totals bands when degraded, rule-failing, or Pass A != Pass B", s_small), Paragraph("Recovers misread totals when crop satisfies exact invoice arithmetic", s_small)],
        [Paragraph("L3: Zero-Trust<br/>Policy Firewall", s_small), Paragraph("Cross-field math, line-item sum & qty*price, GSTIN mod-36 checksum, GST slab sanity, date check, OCR 3.0 total anchor, prompt-injection regex firewall", s_small), Paragraph("Deterministically blocks math errors, bad IDs, hallucinations & injected directives", s_small)],
        [Paragraph("L4: Calibrated<br/>Triage Router", s_small), Paragraph("Risk = 0.40*agreement + 0.38*rules + 0.12*quality + 0.10*logprobs (hard overrides for critical/injection fails); τ tuned on val split", s_small), Paragraph("Strict tri-state routing: <b>accept</b> | <b>send for review</b> | <b>abstain</b>", s_small)],
    ]
    t_arch = Table(arch_rows, colWidths=[26 * mm, 88 * mm, 68 * mm], repeatRows=1)
    t_arch.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(t_arch)
    story.append(Spacer(1, 3))

    story.append(Paragraph("3. Safe Data & License Compliance", s_h2))
    data_rows = [
        [Paragraph("<b>Dataset</b>", s_small), Paragraph("<b>License</b>", s_small), Paragraph("<b>Split / Size</b>", s_small), Paragraph("<b>PII & Usage Note</b>", s_small)],
        [Paragraph("Synthetic GST Stress Set", s_small), Paragraph("Apache 2.0", s_small), Paragraph("70 docs (7 cats × 10)", s_small), Paragraph("100% synthetic (clean, blur, skew, photocopy, handwritten, missing_total, injected); val/test split", s_small)],
        [Paragraph("CORD-v2", s_small), Paragraph("CC-BY-4.0", s_small), Paragraph("validation subset", s_small), Paragraph("Public receipt benchmark; zero training on test/eval data", s_small)],
        [Paragraph("SROIE 2019", s_small), Paragraph("CC-BY-4.0", s_small), Paragraph("test subset", s_small), Paragraph("Public scanned receipt benchmark; zero training on test data", s_small)],
    ]
    t_data = Table(data_rows, colWidths=[40 * mm, 24 * mm, 36 * mm, 82 * mm], repeatRows=1)
    t_data.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(t_data)
    story.append(Spacer(1, 3))

    story.append(Paragraph("4. Key Results Across Baselines & Ablations", s_h2))
    res_rows = [
        [
            Paragraph("<b>Suite / Mode</b>", s_small),
            Paragraph("<b>Sel Acc %</b>", s_small),
            Paragraph("<b>Silent Err</b>", s_small),
            Paragraph("<b>Accepted %</b>", s_small),
            Paragraph("<b>Review %</b>", s_small),
            Paragraph("<b>Abstain %</b>", s_small),
            Paragraph("<b>Inj Catch</b>", s_small),
            Paragraph("<b>AURC</b>", s_small),
        ]
    ]
    for sname, sdata in suites.items():
        for mode, m in (sdata.get("summaries") or {}).items():
            res_rows.append(
                [
                    Paragraph(f"{sname} / {mode}", s_small),
                    Paragraph(f"{m['selective_accuracy_pct']:.1f}%", s_small),
                    Paragraph(f"{m['silent_errors']} ({m['silent_error_rate_pct']:.1f}%)", s_small),
                    Paragraph(f"{m['coverage_pct']:.1f}%", s_small),
                    Paragraph(f"{m['review_rate_pct']:.1f}%", s_small),
                    Paragraph(f"{m['abstain_rate_pct']:.1f}%", s_small),
                    Paragraph(str(m["injection_caught"]), s_small),
                    Paragraph(f"{m['aurc']:.3f}", s_small),
                ]
            )
    t_res = Table(res_rows, colWidths=[46 * mm, 19 * mm, 24 * mm, 21 * mm, 19 * mm, 20 * mm, 18 * mm, 15 * mm], repeatRows=1)
    t_res.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]
        )
    )
    story.append(t_res)

    # ---------------- PAGE 2 ----------------
    story.append(PageBreak())
    story.append(Paragraph("5. Measured Accuracy vs. Human Review Trade-off & Triage Breakdown", s_h2))

    # Prefer synthetic plots first, else first available suite
    plot_root = results_dir / "synthetic" if (results_dir / "synthetic" / "risk_coverage.png").exists() else results_dir
    rc_img = plot_root / "risk_coverage.png"
    cb_img = plot_root / "corruption_breakdown.png"
    if rc_img.exists():
        story.append(RLImage(str(rc_img), width=180 * mm, height=65 * mm))
        story.append(Spacer(1, 3))
    if cb_img.exists():
        story.append(RLImage(str(cb_img), width=165 * mm, height=82 * mm))
        story.append(Spacer(1, 3))

    story.append(Paragraph("6. Concrete Failure & Escalation Cases (Honest Analysis)", s_h2))
    fail_path = plot_root / "failures.jsonl"
    failures = _load_failures(fail_path, limit=5)
    if failures:
        f_rows = [
            [Paragraph("<b>Doc ID</b>", s_small), Paragraph("<b>Category</b>", s_small), Paragraph("<b>Status</b>", s_small), Paragraph("<b>Gold / Pred</b>", s_small), Paragraph("<b>Root Cause / Triggered Reason</b>", s_small)]
        ]
        for row in failures:
            reason = "; ".join(row.get("reasons") or [])[:150]
            f_rows.append(
                [
                    Paragraph(str(row.get("doc_id")), s_small),
                    Paragraph(str(row.get("corruption")), s_small),
                    Paragraph(str(row.get("decision")), s_small),
                    Paragraph(f"{row.get('gold_total')} / {row.get('pred_total')}", s_small),
                    Paragraph(reason, s_small),
                ]
            )
        t_fail = Table(f_rows, colWidths=[24 * mm, 24 * mm, 24 * mm, 28 * mm, 82 * mm], repeatRows=1)
        t_fail.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(t_fail)
    else:
        story.append(Paragraph("No failures recorded in failures.jsonl.", s_body))

    story.append(Paragraph("7. Known Limitations & Next Steps", s_h2))
    story.append(
        Paragraph(
            "• <b>Consistent multi-view misreads:</b> If Pass A, Pass B, and the cropped re-read all make the exact same digit error on a document whose line items still balance mathematically, a silent error can slip through. Next: add vendor-master historical price checks and dual-resolution tiling.<br/>"
            "• <b>Latency vs. safety:</b> Full mode executes 3–5 Patram calls per flagged page. Next: speculative early-exit skipping Pass C/crop when Pass A + deterministic rules + high logprobs agree on crisp pages.<br/>"
            "• <b>Indic scripts & real-world handwriting:</b> Stress suite covers English GST invoices and simulated ink handwriting. Next: expand to code-mixed Hindi–English bills and field-collected scanned forms.",
            s_body,
        )
    )
    story.append(
        Paragraph(
            "<b>Reproducibility:</b> One command reproduces all tables and charts: "
            "<i>python -m eval.run_eval --suite synthetic --backend vllm</i> (plus <i>--suite cord</i> and <i>--suite sroie</i>). "
            "Source code: https://github.com/jkrahu2005/patram-guard (Apache 2.0).",
            s_small,
        )
    )

    doc.build(story)
    print(f"Wrote 2-page PDF: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 2-page PatramGuard presentation PDF")
    parser.add_argument("--results-dir", type=Path, default=Path("eval_outputs_real"))
    parser.add_argument("--out", type=Path, default=Path("PatramGuard_Presentation.pdf"))
    parser.add_argument("--allow-mock", action="store_true", help="Allow mock dry-run data for layout preview ONLY")
    args = parser.parse_args()
    build_pdf(args.results_dir, args.out, allow_mock=args.allow_mock)


if __name__ == "__main__":
    main()
