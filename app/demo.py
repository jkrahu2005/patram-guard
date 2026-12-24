#!/usr/bin/env python3
"""Interactive Gradio demo for PatramGuard (Track 3: Zero silent errors).

Run locally:
    python app/demo.py

Deploy directly to Hugging Face Spaces (set PATRAM_BACKEND=vllm and VLLM_BASE_URL secret,
or use PATRAM_BACKEND=mock for a watermarked UI walkthrough).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

from patram_guard.client import create_client
from patram_guard.pipeline import PatramGuardPipeline
from patram_guard.schemas import Decision

load_dotenv()

SAMPLE_DIR = Path("data/synthetic_stress")


def _load_sample_map() -> dict[str, dict]:
    manifest = SAMPLE_DIR / "manifest.jsonl"
    if not manifest.exists():
        return {}
    chosen: dict[str, dict] = {}
    with manifest.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            cat = row["corruption"]
            if cat not in chosen:
                chosen[cat] = row
    return chosen


SAMPLES = _load_sample_map()


def _decision_badge(decision: Decision) -> str:
    if decision == Decision.ACCEPT:
        return "## Decision: `ACCEPT` (Verified — safe for downstream automation)"
    if decision == Decision.SEND_FOR_REVIEW:
        return "## Decision: `SEND FOR REVIEW` (Blocked — human verification required)"
    return "## Decision: `ABSTAIN` (Insufficient / unreadable evidence — refused to guess)"


def analyze_document(
    image: Image.Image | None,
    sample_key: str,
    mode: str,
    risk_threshold: float,
):
    backend = os.getenv("PATRAM_BACKEND", "vllm")
    client = create_client(backend)
    pipeline = PatramGuardPipeline(client=client, risk_threshold=risk_threshold)

    hint = None
    doc_id = "uploaded_doc"
    if sample_key and sample_key in SAMPLES:
        row = SAMPLES[sample_key]
        if image is None:
            image = Image.open(SAMPLE_DIR / row["image_path"]).convert("RGB")
        doc_id = row["doc_id"]
        if client.backend_name == "mock":
            hint = row

    if image is None:
        return "Upload an invoice image or choose a synthetic sample.", {}, [], ""

    rec = pipeline.run(image, doc_id=doc_id, mode=mode, context_hint=hint)
    mock_note = (
        "\n\n> **Note:** Running in `mock` dry-run mode (offline UI preview only). "
        "Connect `PATRAM_BACKEND=vllm` or `transformers` for live `bharatgenai/Patram1.5-7B` inference."
        if client.backend_name == "mock"
        else ""
    )

    summary_md = (
        f"{_decision_badge(rec.decision)}\n\n"
        f"- **Risk Score:** `{rec.signals.total_risk_score:.3f}` (threshold: `{risk_threshold:.2f}`)\n"
        f"- **Pass A ↔ Pass B Agreement:** `{rec.signals.pass_a_vs_b_agreement:.2%}`\n"
        f"- **Crop Recovery Applied:** `{rec.signals.crop_recovery_applied}` "
        f"(improved: `{rec.signals.crop_improved_agreement}`)\n"
        f"- **Latency:** `{rec.latency_ms:.1f} ms`\n"
        f"- **Reasons:**\n"
        + "\n".join(f"  - {r}" for r in rec.decision_reasons)
        + mock_note
    )

    check_rows = [
        [c.name, "PASS" if c.passed else "FAIL", c.severity.upper(), c.message]
        for c in rec.checks
    ]

    return summary_md, rec.model_dump(mode="json"), check_rows, rec.raw_ocr3_text


def _preview_sample(sample_key: str):
    if sample_key and sample_key in SAMPLES:
        row = SAMPLES[sample_key]
        return Image.open(SAMPLE_DIR / row["image_path"]).convert("RGB")
    return None


def build_ui():
    import gradio as gr

    sample_choices = list(SAMPLES.keys())
    default_sample = sample_choices[0] if sample_choices else None
    default_img = _preview_sample(default_sample) if default_sample else None
    with gr.Blocks(title="PatramGuard — Zero-Trust Document Verification Gate") as demo:
        gr.Markdown(
            "# PatramGuard — Zero Silent Errors with Patram 1.5\n"
            "Upload an invoice/receipt (synthetic or public only — **never real PII**) or pick a built-in stress sample "
            "to inspect multi-view extraction, OCR 3.0 prompt-injection quarantine, deterministic checks, and calibrated triage."
        )
        with gr.Row():
            with gr.Column(scale=1):
                img_in = gr.Image(value=default_img, type="pil", label="Document Page Image")
                sample_dd = gr.Dropdown(
                    choices=sample_choices,
                    value=default_sample,
                    label="Or pick a synthetic stress-test sample",
                )
                mode_dd = gr.Dropdown(
                    choices=["full", "rules_agreement", "native_abstain", "raw"],
                    value="full",
                    label="Pipeline Mode (Ablation)",
                )
                thresh_sl = gr.Slider(0.05, 0.90, value=0.25, step=0.05, label="Risk Threshold (τ)")
                run_btn = gr.Button("Verify Document", variant="primary")
            with gr.Column(scale=1):
                summary_out = gr.Markdown(label="Triage Decision")
        checks_out = gr.Dataframe(
            headers=["Check", "Status", "Severity", "Message"],
            label="Deterministic & Cross-View Checks",
            column_widths=["22%", "9%", "10%", "59%"],
            wrap=True,
        )
        with gr.Accordion("OCR 3.0 Quarantined Transcription", open=False):
            ocr_out = gr.Textbox(lines=10, label="Raw OCR 3.0 Text")
        with gr.Accordion("Full Audit JSON Record", open=False):
            json_out = gr.JSON(label="Audit JSON")

        sample_dd.change(fn=_preview_sample, inputs=[sample_dd], outputs=[img_in])
        run_btn.click(
            fn=analyze_document,
            inputs=[img_in, sample_dd, mode_dd, thresh_sl],
            outputs=[summary_out, json_out, checks_out, ocr_out],
        )
    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
