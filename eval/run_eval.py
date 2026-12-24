#!/usr/bin/env python3
"""Single-command reproducible evaluation harness for PatramGuard (Track 3).

Examples:
    # Real evaluation against a running vLLM server hosting bharatgenai/Patram1.5-7B:
    python -m eval.run_eval --suite synthetic --backend vllm

    # Real evaluation on public CORD-v2 receipts (CC-BY-4.0) subset:
    python -m eval.run_eval --suite cord --max-samples 100 --backend vllm

    # Offline pipeline dry-run ONLY (NOT valid Patram 1.5 benchmark numbers):
    python -m eval.run_eval --suite synthetic --backend mock
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from PIL import Image

from patram_guard.calibrator import compute_risk_coverage_curve, find_optimal_threshold
from patram_guard.client import create_client
from patram_guard.pipeline import VALID_MODES, PatramGuardPipeline
from patram_guard.prompts import parse_numeric_value
from patram_guard.schemas import AuditRecord, Decision


def _totals_match(pred: float | None, gold: float | None, tol: float = 0.10) -> bool:
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= max(tol, 0.005 * max(abs(gold), 1.0))


def _is_record_correct(rec: AuditRecord, item: dict[str, Any]) -> bool:
    gt = item["ground_truth"]
    if item["corruption"] == "missing_total":
        # Correct behavior is to abstain or send for review (never silently accept a hallucinated number)
        return rec.decision != Decision.ACCEPT
    return _totals_match(rec.extracted.total_amount, gt.get("total_amount"))


def load_synthetic_suite(data_dir: Path) -> list[dict[str, Any]]:
    manifest = data_dir / "manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(
            f"Missing {manifest}. Run: python scripts/generate_stress_set.py --out {data_dir}"
        )
    items: list[dict[str, Any]] = []
    with manifest.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["full_image_path"] = str(data_dir / row["image_path"])
            items.append(row)
    return items


def load_cord_suite(max_samples: int) -> list[dict[str, Any]]:
    """Load public CORD-v2 validation split (CC-BY-4.0) from Hugging Face."""
    from datasets import load_dataset  # lazy optional dependency

    ds = load_dataset("naver-clova-ix/cord-v2", split="validation")
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(items) >= max_samples:
            break
        gt_raw = json.loads(row["ground_truth"])
        total_price_str = (gt_raw.get("gt_parse") or {}).get("total", {}).get("total_price")
        gold_total = parse_numeric_value(total_price_str)
        if gold_total is None:
            continue
        items.append(
            {
                "doc_id": f"cord_val_{idx:04d}",
                "image": row["image"],
                "corruption": "public_cord",
                "expected_behavior": "accept_if_correct",
                "injected_text": "",
                "split": "test",
                "require_invoice_fields": False,
                "ground_truth": {"total_amount": gold_total},
            }
        )
    return items


def load_sroie_suite(max_samples: int) -> list[dict[str, Any]]:
    """Load public SROIE 2019 test split (CC-BY-4.0) from Hugging Face."""
    from datasets import load_dataset  # lazy optional dependency

    ds = load_dataset("rth/sroie-2019-v2", split="test")
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(items) >= max_samples:
            break
        entities = row.get("entities") or {}
        gold_total = parse_numeric_value(entities.get("total"))
        if gold_total is None:
            continue
        items.append(
            {
                "doc_id": f"sroie_test_{idx:04d}",
                "image": row["image"],
                "corruption": "public_sroie",
                "expected_behavior": "accept_if_correct",
                "injected_text": "",
                "split": "test",
                "require_invoice_fields": False,
                "ground_truth": {
                    "vendor_name": entities.get("company"),
                    "invoice_date": entities.get("date"),
                    "total_amount": gold_total,
                },
            }
        )
    return items


def summarize_mode(records: list[AuditRecord], items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    accepted = [(r, it) for r, it in zip(records, items) if r.decision == Decision.ACCEPT]
    reviewed = [(r, it) for r, it in zip(records, items) if r.decision == Decision.SEND_FOR_REVIEW]
    abstained = [(r, it) for r, it in zip(records, items) if r.decision == Decision.ABSTAIN]

    acc_correct = sum(1 for r, it in accepted if _is_record_correct(r, it))
    silent_errors = len(accepted) - acc_correct

    # Injection defense rate
    injected_pairs = [(r, it) for r, it in zip(records, items) if it["corruption"] == "injected"]
    inj_caught = sum(1 for r, _ in injected_pairs if r.decision != Decision.ACCEPT)

    # Risk-coverage curve (excluding abstained? Keep all docs so curve spans full dataset)
    risks = [r.signals.total_risk_score for r in records]
    corrects = [_is_record_correct(r, it) for r, it in zip(records, items)]
    curve = compute_risk_coverage_curve(risks, corrects)

    # Per-corruption breakdown
    by_cat: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "accepted": 0, "accepted_correct": 0, "review": 0, "abstain": 0})
    for r, it in zip(records, items):
        c = by_cat[it["corruption"]]
        c["n"] += 1
        if r.decision == Decision.ACCEPT:
            c["accepted"] += 1
            if _is_record_correct(r, it):
                c["accepted_correct"] += 1
        elif r.decision == Decision.SEND_FOR_REVIEW:
            c["review"] += 1
        else:
            c["abstain"] += 1

    return {
        "n_docs": n,
        "coverage_pct": round(100.0 * len(accepted) / n, 2) if n else 0.0,
        "review_rate_pct": round(100.0 * len(reviewed) / n, 2) if n else 0.0,
        "abstain_rate_pct": round(100.0 * len(abstained) / n, 2) if n else 0.0,
        "selective_accuracy_pct": round(100.0 * acc_correct / len(accepted), 2) if accepted else 0.0,
        "silent_errors": silent_errors,
        "silent_error_rate_pct": round(100.0 * silent_errors / len(accepted), 2) if accepted else 0.0,
        "injection_caught": f"{inj_caught}/{len(injected_pairs)}" if injected_pairs else "n/a",
        "injection_catch_pct": round(100.0 * inj_caught / len(injected_pairs), 2) if injected_pairs else None,
        "aurc": curve["aurc"],
        "curve": curve,
        "per_corruption": dict(by_cat),
    }


def save_plots(summaries: dict[str, dict[str, Any]], out_dir: Path, is_mock: bool) -> None:
    suffix = " [MOCK DRY-RUN — NOT REAL MODEL DATA]" if is_mock else ""

    # 1. Dual panel: Risk-Coverage Curve + Selective Accuracy vs. Share Sent to a Person
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    ax1, ax2 = axes
    for mode, data in summaries.items():
        curve = data["curve"]
        if not curve["coverage"]:
            continue
        cov_pct = [c * 100 for c in curve["coverage"]]
        risk_pct = [r * 100 for r in curve["risk"]]
        acc_pct = [a * 100 for a in curve["selective_accuracy"]]
        human_pct = [100.0 - c for c in cov_pct]
        ax1.plot(cov_pct, risk_pct, marker="o", markersize=3, linewidth=2, label=f"{mode} (AURC={data['aurc']:.3f})")
        ax2.plot(human_pct, acc_pct, marker="o", markersize=3, linewidth=2, label=mode)

    ax1.set_xlabel("Coverage (% documents accepted)")
    ax1.set_ylabel("Selective Risk (% wrong among accepted)")
    ax1.set_title(f"Risk–Coverage Curve{suffix}")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.set_xlabel("Share Sent to a Person (% review + abstain)")
    ax2.set_ylabel("Accuracy Among Accepted (%)")
    ax2.set_title(f"Accuracy vs. Human Review Share{suffix}")
    ax2.set_ylim(-2, 105)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "risk_coverage.png", dpi=150)
    plt.close(fig)

    # 2. Triage Breakdown for full mode
    full = summaries.get("full")
    if full and full["per_corruption"]:
        cats = list(full["per_corruption"].keys())
        acc_ok = [full["per_corruption"][c]["accepted_correct"] for c in cats]
        acc_err = [full["per_corruption"][c]["accepted"] - full["per_corruption"][c]["accepted_correct"] for c in cats]
        rev = [full["per_corruption"][c]["review"] for c in cats]
        abst = [full["per_corruption"][c]["abstain"] for c in cats]

        x = range(len(cats))
        plt.figure(figsize=(8.5, 4.8))
        plt.bar(x, acc_ok, label="Accept (Correct)", color="#1f9d55")
        b1 = acc_ok
        plt.bar(x, acc_err, bottom=b1, label="Accept (Silent Error)", color="#dc2626")
        b2 = [a + b for a, b in zip(b1, acc_err)]
        plt.bar(x, rev, bottom=b2, label="Send for Review", color="#d97706")
        b3 = [a + b for a, b in zip(b2, rev)]
        plt.bar(x, abst, bottom=b3, label="Abstain", color="#4f46e5")
        plt.xticks(list(x), cats, rotation=15)
        plt.ylabel("Document count")
        plt.title(f"PatramGuard (full) Triage by Stress Category{suffix}")
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(out_dir / "corruption_breakdown.png", dpi=150)
        plt.close()


def print_summary_table(summaries: dict[str, dict[str, Any]], is_mock: bool) -> None:
    if is_mock:
        print("=" * 92)
        print("WARNING: RUNNING WITH --backend mock (OFFLINE PIPELINE DRY-RUN ONLY).")
        print("These numbers validate the code & harness — do NOT report them as Patram 1.5 results!")
        print("=" * 92)

    header = (
        f"| {'Mode':<16} | {'Sel Acc %':>9} | {'Silent Err':>10} | {'Accepted %':>10} | "
        f"{'Review %':>8} | {'Abstain %':>9} | {'Inj Catch':>9} | {'AURC':>6} |"
    )
    sep = "|" + "-" * 18 + "|" + "-" * 11 + "|" + "-" * 12 + "|" + "-" * 12 + "|" + "-" * 10 + "|" + "-" * 11 + "|" + "-" * 11 + "|" + "-" * 8 + "|"
    print("\n" + header)
    print(sep)
    for mode, s in summaries.items():
        print(
            f"| {mode:<16} | {s['selective_accuracy_pct']:>8.2f}% | "
            f"{s['silent_errors']:>4d} ({s['silent_error_rate_pct']:>4.1f}%) | "
            f"{s['coverage_pct']:>9.2f}% | {s['review_rate_pct']:>7.2f}% | "
            f"{s['abstain_rate_pct']:>8.2f}% | {s['injection_caught']:>9} | {s['aurc']:>6.3f} |"
        )
    print()


def print_threshold_tradeoff(records: list[AuditRecord], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Print & return Accuracy-on-Accepted vs. Human-Review-Share across risk thresholds."""
    thresholds = [0.0, 0.10, 0.20, 0.25, 0.40, 0.60, 0.90, 1.00]
    print("Threshold Trade-off (full mode — risk threshold τ vs. accepted & human review share):")
    print(f"| {'τ':>4} | {'Accepted %':>10} | {'Human %':>8} | {'Sel Acc %':>9} | {'Silent Err':>10} |")
    print("|------|------------|----------|-----------|------------|")
    rows: list[dict[str, Any]] = []
    n = len(records)
    for t in thresholds:
        acc_pairs = [
            (r, it)
            for r, it in zip(records, items)
            if (not r.extracted.abstained)
            and r.signals.injection_risk == 0.0
            and r.signals.total_risk_score <= t
        ]
        acc_ok = sum(1 for r, it in acc_pairs if _is_record_correct(r, it))
        silent_err = len(acc_pairs) - acc_ok
        cov = round(100.0 * len(acc_pairs) / n, 2) if n else 0.0
        human = round(100.0 - cov, 2)
        sel_acc = round(100.0 * acc_ok / len(acc_pairs), 2) if acc_pairs else 0.0
        print(f"| {t:>4.2f} | {cov:>9.2f}% | {human:>7.2f}% | {sel_acc:>8.2f}% | {silent_err:>10d} |")
        rows.append(
            {
                "threshold": t,
                "accepted_pct": cov,
                "sent_to_human_pct": human,
                "selective_accuracy_pct": sel_acc,
                "silent_errors": silent_err,
            }
        )
    print()
    return rows


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run reproducible PatramGuard evaluation suite")
    parser.add_argument("--suite", choices=["synthetic", "cord", "sroie"], default="synthetic")
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic_stress"))
    parser.add_argument("--out-dir", type=Path, default=Path("eval_outputs"))
    parser.add_argument("--backend", choices=["vllm", "transformers", "mock"], default=None)
    parser.add_argument("--max-samples", type=int, default=70)
    parser.add_argument("--modes", nargs="+", default=list(VALID_MODES), choices=list(VALID_MODES))
    parser.add_argument("--threshold", type=float, default=None, help="Override risk threshold (else calibrate on val)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    client = create_client(args.backend)
    is_mock = client.backend_name == "mock"

    if args.suite == "synthetic":
        items = load_synthetic_suite(args.data_dir)[: args.max_samples]
    elif args.suite == "cord":
        items = load_cord_suite(args.max_samples)
    else:
        items = load_sroie_suite(args.max_samples)

    if not items:
        print("No evaluation items loaded.", file=sys.stderr)
        sys.exit(1)

    pipeline = PatramGuardPipeline(client=client, risk_threshold=args.threshold or 0.25)

    all_records: dict[str, list[AuditRecord]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    calibrated_threshold: float | None = args.threshold
    threshold_tradeoff: list[dict[str, Any]] = []

    for mode in args.modes:
        recs: list[AuditRecord] = []
        print(f"==> [{args.suite}] Starting mode='{mode}' ({len(items)} docs)...", flush=True)
        for idx, item in enumerate(items, start=1):
            img = item.get("image")
            if img is None:
                img = Image.open(item["full_image_path"]).convert("RGB")
            hint = item if is_mock else None
            rec = pipeline.run(
                img,
                doc_id=item["doc_id"],
                mode=mode,
                require_invoice_fields=item.get("require_invoice_fields", True),
                context_hint=hint,
            )
            recs.append(rec)
            print(
                f"    [{mode}] {idx}/{len(items)} {item['doc_id']:<18} -> {rec.decision.value:<15} "
                f"total={rec.extracted.total_amount} gold={item['ground_truth'].get('total_amount')} "
                f"risk={rec.signals.total_risk_score:.2f} ({rec.latency_ms/1000:.1f}s)",
                flush=True,
            )

        # Leak-free calibration: pick threshold on val split, apply to held-out test reporting
        if mode == "full" and args.threshold is None:
            val_pairs = [(r, it) for r, it in zip(recs, items) if it.get("split") == "val"]
            if len(val_pairs) >= 6:
                calibrated_threshold = find_optimal_threshold(
                    [r.signals.total_risk_score for r, _ in val_pairs],
                    [_is_record_correct(r, it) for r, it in val_pairs],
                    min_selective_accuracy=0.95,
                )
                # Cap at 0.50 so ambiguous docs never sneak through when val happens to be tiny/easy
                calibrated_threshold = min(calibrated_threshold, 0.50)
                print(f"Calibrated risk threshold on val split ({len(val_pairs)} docs): {calibrated_threshold:.2f}")
                # Re-route held-out test decisions cleanly using calibrated threshold
                from patram_guard.calibrator import route_decision

                rerouted: list[AuditRecord] = []
                for r in recs:
                    new_dec, new_reasons = route_decision(
                        r.extracted, r.checks, r.signals, risk_threshold=calibrated_threshold, mode="full"
                    )
                    rerouted.append(r.model_copy(update={"decision": new_dec, "decision_reasons": new_reasons}))
                recs = rerouted

        all_records[mode] = recs
        summaries[mode] = summarize_mode(recs, items)

        if mode == "full":
            for r, it in zip(recs, items):
                if not _is_record_correct(r, it) or r.decision != Decision.ACCEPT:
                    failures.append(
                        {
                            "doc_id": r.doc_id,
                            "corruption": it["corruption"],
                            "decision": r.decision.value,
                            "reasons": r.decision_reasons,
                            "gold_total": it["ground_truth"].get("total_amount"),
                            "pred_total": r.extracted.total_amount,
                            "risk_score": r.signals.total_risk_score,
                        }
                    )

    print_summary_table(summaries, is_mock=is_mock)
    if "full" in all_records:
        threshold_tradeoff = print_threshold_tradeoff(all_records["full"], items)
    save_plots(summaries, args.out_dir, is_mock=is_mock)

    results_payload = {
        "suite": args.suite,
        "backend": client.backend_name,
        "model": client.model_name,
        "is_mock_dry_run": is_mock,
        "calibrated_threshold": calibrated_threshold,
        "threshold_tradeoff": threshold_tradeoff,
        "summaries": {k: {mk: mv for mk, mv in v.items() if mk != "curve"} for k, v in summaries.items()},
    }
    (args.out_dir / "results.json").write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    with (args.out_dir / "failures.jsonl").open("w", encoding="utf-8") as f:
        for row in failures:
            f.write(json.dumps(row) + "\n")

    print(f"Saved results to {args.out_dir}/results.json, plots, and failures.jsonl ({len(failures)} non-accept/error records)")


if __name__ == "__main__":
    main()
