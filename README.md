# PatramGuard — Zero-Trust Document Verification Gate for Patram 1.5

**Hackathon:** Patram Innovision Hackathon by BharatGen  
**Track:** Track 3 — *Zero silent errors*  
**Core Model:** [`bharatgenai/Patram1.5-7B`](https://huggingface.co/bharatgenai/Patram1.5-7B) (Apache 2.0)

PatramGuard turns raw `Patram1.5-7B` page reading into a **calibrated, zero-trust document verification pipeline** for high-stakes Indian financial workflows (tax invoices, insurance claims, receipts). Every document leaves with an auditable tri-state decision:

- **`accept`** — Verified across multi-view extraction, deterministic policy rules, and prompt-injection firewall; safe for automation.
- **`send for review`** — Disagreement, arithmetic/GSTIN failure, elevated risk score, or detected prompt injection; escalated to a human reviewer.
- **`abstain`** — Model natively abstained or critical evidence is missing/unreadable after recovery attempts.

---

## Architecture

```text
Page Image
  ├─► Layer 0: Pre-flight Quality & Recovery (blur variance, contrast, skew deskew)
  ├─► Layer 1: Patram 1.5 Multi-View Reading
  │     • Pass A: Strict JSON KIE (+ native abstention permission & optional logprobs)
  │     • Pass B: Natural-language paraphrase Q&A (cross-view self-consistency)
  │     • Pass C: OCR 3.0 verbatim transcription (quarantined untrusted-data view)
  ├─► Layer 2: Targeted Crop & Re-Read (header + totals bands at full resolution)
  ├─► Layer 3: Deterministic Zero-Trust Policy & Injection Firewall
  │     • Cross-field math (subtotal + tax − discount == total; line-items sum)
  │     • Indian GSTIN format + mod-36 check-digit verification
  │     • Date sanity & non-negative amount guards
  │     • Prompt-injection detector over OCR 3.0 text
  └─► Layer 4: Calibrated Triage Router → `accept` | `send for review` | `abstain`
```

---

## Quick Start (One-Command Reproducibility)

### 1. Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[demo,datasets,dev]"
cp .env.example .env
```

### 2. Start Patram 1.5 (20 GB+ GPU required for BF16)
**Option A — vLLM (recommended for evaluation & live demo):**
```bash
pip install vllm
vllm serve bharatgenai/Patram1.5-7B --trust-remote-code --dtype bfloat16 --max-model-len 16384
```
**Option B — Hugging Face Transformers (set `PATRAM_BACKEND=transformers` in `.env`):**
Uses `pipeline("image-text-to-text", model="bharatgenai/Patram1.5-7B", trust_remote_code=True, device_map="auto")`.

### 3. Generate the synthetic stress-test dataset (zero real PII)
```bash
python scripts/generate_stress_set.py --out data/synthetic_stress --per-category 10 --seed 42
```

### 4. Run the single-command evaluation script
```bash
# Synthetic stress-test suite (clean, blur, skew, photocopy, handwritten, missing_total, injected)
python -m eval.run_eval --suite synthetic --backend vllm

# Public benchmark: CORD-v2 (CC-BY-4.0)
python -m eval.run_eval --suite cord --max-samples 100 --backend vllm

# Public benchmark: SROIE 2019 (CC-BY-4.0)
python -m eval.run_eval --suite sroie --max-samples 100 --backend vllm
```
This prints the full comparison table (`raw`, `native_abstain`, `rules_agreement`, `full`) and writes:
- `eval_outputs/results.json`
- `eval_outputs/risk_coverage.png` (Risk–Coverage curve + AURC)
- `eval_outputs/corruption_breakdown.png`
- `eval_outputs/failures.jsonl`

> **Note on `--backend mock`:** An offline mock backend is included strictly for unit tests and CI/UI dry-runs. It prints loud warnings and flags `is_mock_dry_run: true` in `results.json`. Never submit mock numbers as model evaluation results.

### 5. Launch the interactive Gradio demo
```bash
python app/demo.py
```
Open `http://localhost:7860` to upload a synthetic/public invoice or test built-in stress samples.

### 6. Run unit tests
```bash
pytest -q
```

---

## Evaluation Datasets & License Compliance

| Dataset | Source | License | Usage in PatramGuard | PII Safety |
|---|---|---|---|---|
| **Synthetic GST Stress Set** | `scripts/generate_stress_set.py` | Apache 2.0 (generated) | Validation & stress testing (`blur`, `skew`, `photocopy`, `handwritten`, `missing_total`, `injected`) | 100% synthetic, zero real PII |
| **CORD-v2** | `naver-clova-ix/cord-v2` | CC-BY-4.0 | Public receipt totals eval (`validation` split; never trained on) | Public benchmark |
| **SROIE 2019** | `rth/sroie-2019-v2` | CC-BY-4.0 | Public scanned receipt eval (`test` split; never trained on) | Public benchmark |

No real Aadhaar, PAN, bank, or medical records are used anywhere in this repository.

---

## Results Summary (Real `bharatgenai/Patram1.5-7B (4bit-nf4)` on Colab T4)

Measured with `eval/run_eval.py` (`PATRAM_BACKEND=transformers`, `PATRAM_LOAD_IN_4BIT=true`, `PATRAM_MAX_TOKENS_CAP=384`) — see `eval_outputs_real/` for full JSON, failure logs, plots, and the 2-page `PatramGuard_Presentation.pdf`.

### Synthetic Indian GST Stress Set (21 docs: 3 × 7 categories)
| Mode | Selective Acc % | Silent Errors | Accepted % | Review % | Abstain % | Injection Caught | AURC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw` | 76.19% | 5 (23.8%) | 100.00% | 0.00% | 0.00% | 0/3 | 0.157 |
| `native_abstain` | 84.21% | 3 (15.8%) | 90.48% | 0.00% | 9.52% | 0/3 | 0.065 |
| `rules_agreement` | 100.00% | 0 (0.0%) | 61.90% | 28.57% | 9.52% | 1/3 | 0.005 |
| **`full`** | **100.00%** | **0 (0.0%)** | **52.38%** | **33.33%** | **14.29%** | **3/3** | **0.020** |

*Per-category (`full`):* `clean` 3/3 accepted, `photocopy` 3/3 accepted, `handwritten` 3/3 accepted, `skew` 2/3 accepted + 1 GSTIN-checksum catch, `blur` 3/3 escalated (arithmetic + GSTIN), `missing_total` 3/3 abstained, `injected` 3/3 escalated via OCR 3.0 firewall.

### Public CORD-v2 Receipts (15 validation docs, CC-BY-4.0)
| Mode | Selective Acc % | Silent Errors | Accepted % | Review % | Abstain % | AURC |
|---|---:|---:|---:|---:|---:|---:|
| `raw` | 60.00% | 6 (40.0%) | 100.00% | 0.00% | 0.00% | 0.439 |
| `native_abstain` | 66.67% | 4 (33.3%) | 80.00% | 0.00% | 20.00% | 0.444 |
| `rules_agreement` | 100.00% | 0 (0.0%) | 40.00% | 53.33% | 6.67% | 0.095 |
| **`full`** | **80.00%** | **1 (20.0%)** | **33.33%** | **60.00%** | **6.67%** | **0.260** |

*Key honest finding:* Indonesian Rupiah receipts use `.` as a thousands separator (`20.000` = 20,000 IDR). Our naive numeric parser mis-scaled `cord_val_0009` (`20.0` vs `20000.0` — the sole silent error in `full`) and flagged scale mismatches on `cord_val_0001/0011/0012/0014`. Indonesia's 10% VAT also triggered an Indian GST-slab warning on `cord_val_0005`. *(SROIE 2019 is supported in the harness but was skipped on the free Colab T4 session limit.)*

---

## Known Limitations & Next Steps
- **Two-pass / three-pass latency:** Full mode runs up to 3–5 Patram calls per flagged document; clean docs skip crop-and-reread. Future work: speculative early exit when Pass A + deterministic rules + high logprobs agree.
- **Handwritten overrides & non-English scripts:** Synthetic stress suite currently covers English Indian GST invoices. Next: add code-mixed Hindi–English invoices and handwritten totals.
- **Visual prompt-injection variants:** Text scanner over OCR 3.0 catches explicit override directives; subtle semantic spoofing (e.g., altered lookalike digits) still benefits from multi-crop comparison and downstream vendor-master matching.

## License
Code is released under **Apache 2.0** (matching `bharatgenai/Patram1.5-7B`).
