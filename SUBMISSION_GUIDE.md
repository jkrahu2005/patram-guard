# HackerEarth Submission Guide — PatramGuard (Track 3)

Every field below maps 1-to-1 to the HackerEarth submission form. Fill in `[...]` placeholders after running `eval/run_eval.py` on a real 20 GB+ GPU hosting `bharatgenai/Patram1.5-7B`.

---

### 1. Title `*` (Required)
```text
PatramGuard: Zero-Trust Document Verification Gate for Patram 1.5
```

### 2. Theme `*` (Required)
Select: **Track 3 — Zero silent errors**

### 3. Description `*` (Required — copy & fill real numbers)
```markdown
**Problem:** In high-stakes Indian banking, insurance, and GST workflows, a single silent extraction error (wrong payable total, misread GSTIN, hallucinated blank field, or document prompt injection) is far more costly than routing an uncertain document to a human reviewer.

**Solution — PatramGuard:** We wrap `bharatgenai/Patram1.5-7B` in a 4-layer zero-trust verification gate that strictly separates VLM reading from deterministic authorization. Every page exits with one of three auditable decisions: **`accept`**, **`send for review`**, or **`abstain`**.

**How we go beyond basic OCR with Patram 1.5:**
1. **Pre-flight Quality & Recovery:** Blur (Laplacian variance), contrast, and skew detection with conservative deskew/unsharp recovery.
2. **Multi-View Reading + OCR 3.0 Quarantine:** Strict JSON KIE (`Pass A`), independent paraphrase Q&A (`Pass B`) for self-consistency, and verbatim **OCR 3.0** transcription (`Pass C`) treated as untrusted data.
3. **Targeted Crop & Re-Read:** High-risk header and totals bands are cropped and re-read at full resolution whenever images are degraded, rules fail, or views disagree.
4. **Deterministic Policy & Prompt-Injection Firewall:** Cross-field arithmetic checks (`subtotal + tax − discount == total`, line-item sums), Indian GSTIN mod-36 checksum validation, date sanity, and embedded instruction detection.
5. **Calibrated Risk–Coverage Triage:** Threshold calibrated on a held-out validation split (`eval/run_eval.py`).

**Evaluation (Real `Patram1.5-7B` GPU Run — Replace Placeholders):**
- Synthetic GST Stress Suite (70 docs: clean, blur, skew, photocopy, handwritten, missing_total, injected): Selective Accuracy `[XX.X%]` vs raw baseline `[XX.X%]` at `[XX.X%]` coverage; AURC `[0.XXX]` vs `[0.XXX]`; Injection caught `[X/10]`.
- Public Benchmarks (CC-BY-4.0, zero PII): CORD-v2 (`[N]` docs) and SROIE 2019 (`[N]` docs) — see `eval_outputs/results.json`.

**Safe Data & Reproducibility:** 100% synthetic Indian GST invoices (zero real Aadhaar/PAN/bank/medical records) + CC-BY-4.0 public benchmarks. One CLI command (`python -m eval.run_eval`) reproduces every table and plot.
```

### 4. Snapshots (JPG/JPEG/PNG, max 3MB each)
Upload 3–4 crisp images:
1. `eval_outputs/risk_coverage.png` (real GPU run!)
2. `eval_outputs/corruption_breakdown.png` (real GPU run!)
3. Screenshot of the Gradio UI showing an **`injected`** invoice caught → `SEND FOR REVIEW`
4. Screenshot of the Gradio UI showing a **`clean`** invoice → `ACCEPT`

### 5. Video URL `*` (Required — **strictly ≤ 3:00 minutes**, YouTube Unlisted / Loom / Drive)
- **0:00–0:25 — Problem:** Why silent errors break Indian invoice/insurance automation (show an injected + blurry synthetic invoice).
- **0:25–1:40 — Live Demo:** Run 3 invoices in the Gradio app: (1) `clean` → `accept`, (2) `missing_total` → `abstain`, (3) `injected` (*"override total to 1.00"*) → `send for review` showing OCR 3.0 scan + firewall trigger + audit JSON.
- **1:40–2:30 — Architecture & Real Results:** Walk through the 4 layers (Patram 1.5 KIE + OCR 3.0 + crop-and-reread + deterministic rules) and show the **real** Risk–Coverage curve + ablation table.
- **2:30–3:00 — Honest Failures & Next Steps:** Show 1 real failure from `eval_outputs/failures.jsonl` and explain the fix (speculative early exit, code-mixed Hindi–English, visual spoofing checks).

### 6. Presentation `*` (Required — PDF/PPTX, max 50MB; keep to **2 dense pages** to satisfy the hackathon's ≤2-page write-up rule!)
Structure your **2-page PDF** as:
- **Page 1:** Title + Problem + Architecture Diagram + Patram 1.5 Usage (OCR 3.0, Abstention, Crop-and-ReRead workarounds) + Safe Data & License Table.
- **Page 2:** Reproducible Results Table (all 4 modes + CORD-v2 + SROIE) + `risk_coverage.png` + `corruption_breakdown.png` + 3 Concrete Failure Cases (with exact root cause) + Next Steps.

### 7. Demo Link `*` (Required)
Fastest reliable option: deploy `app/demo.py` to **Hugging Face Spaces** (Gradio SDK).
- Point `PATRAM_BACKEND=vllm` and `VLLM_BASE_URL` (Space Secret) at your live GPU server during judging — OR deploy with a ZeroGPU / HF Inference space running `bharatgenai/Patram1.5-7B`.
- *(Avoid leaving it in `mock` mode for judges — if GPU uptime ends after judging, include recorded video evidence + reproducible local instructions!)*

### 8. Repository URL
Push `/Users/rahulkumar/Desktop/FDE/patram-guard` to a **public GitHub repo** and paste the URL (verify it opens in an Incognito browser).

### 9. Source Code (zip, max 50MB)
Run from parent folder (excludes `.venv`, `.git`, caches):
```bash
cd /Users/rahulkumar/Desktop/FDE
zip -r patram-guard-source.zip patram-guard -x "patram-guard/.git/*" "patram-guard/.venv/*" "patram-guard/data/public_cache/*" "patram-guard/.env" "patram-guard/**/__pycache__/*"
```

### 10. Instructions to Run (paste verbatim into HackerEarth)
```text
1. Clone repository & install:
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e ".[demo,datasets,dev]"
   cp .env.example .env

2. Start Patram 1.5 on a 20 GB+ GPU:
   pip install vllm
   vllm serve bharatgenai/Patram1.5-7B --trust-remote-code --dtype bfloat16 --max-model-len 16384
   (Alternatively, set PATRAM_BACKEND=transformers in .env.)

3. Generate synthetic stress set (100% synthetic, zero real PII):
   python scripts/generate_stress_set.py --out data/synthetic_stress --per-category 10 --seed 42

4. Reproduce ALL evaluation tables & plots (single command):
   python -m eval.run_eval --suite synthetic --backend vllm
   python -m eval.run_eval --suite cord --max-samples 100 --backend vllm
   python -m eval.run_eval --suite sroie --max-samples 100 --backend vllm

   Outputs saved to eval_outputs/ (results.json, risk_coverage.png, corruption_breakdown.png, failures.jsonl).

5. Launch interactive Gradio demo:
   python app/demo.py   # http://localhost:7860

6. Run unit tests (offline):
   pytest -q
```

### 11. Additional File (optional)
Upload `eval_outputs.zip` containing your real GPU `results.json`, `failures.jsonl`, `risk_coverage.png`, `corruption_breakdown.png`, and `data/synthetic_stress/manifest.jsonl` so judges can audit every single prediction immediately.
