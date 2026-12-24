#!/usr/bin/env bash
# One-command real GPU evaluation runner for PatramGuard (Track 3: Zero silent errors).
# Target hardware: 24 GB+ NVIDIA GPU (L4, A10G, RTX 4090, A100) on RunPod / Vast.ai / EC2 / Linux.
#
# Usage:
#   chmod +x scripts/run_cloud_gpu.sh
#   ./scripts/run_cloud_gpu.sh

set -euo pipefail

MODEL="${PATRAM_MODEL:-bharatgenai/Patram1.5-7B}"
PORT="${VLLM_PORT:-8000}"
CORD_SAMPLES="${CORD_SAMPLES:-100}"
SROIE_SAMPLES="${SROIE_SAMPLES:-100}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
OUT_BASE="${OUT_BASE:-eval_outputs_real}"

echo "==> Checking Hugging Face token for gated model ${MODEL}"
if [ -z "${HF_TOKEN:-}" ]; then
  read -rsp "Enter your Hugging Face Read token (HF_TOKEN): " HF_TOKEN
  echo
  export HF_TOKEN
fi
export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"

echo "==> Installing PatramGuard + vLLM dependencies"
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[datasets,dev]" vllm

echo "==> Generating synthetic 70-doc stress set (if missing)"
if [ ! -f "data/synthetic_stress/manifest.jsonl" ]; then
  python3 scripts/generate_stress_set.py --out data/synthetic_stress --per-category 10 --seed 42
fi

echo "==> Running offline unit tests first"
pytest -q

echo "==> Starting vLLM server for ${MODEL} on port ${PORT}"
vllm serve "${MODEL}" \
  --trust-remote-code \
  --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  > /tmp/vllm_patram.log 2>&1 &
VLLM_PID=$!

cleanup() {
  echo "==> Stopping vLLM server (PID ${VLLM_PID})"
  kill "${VLLM_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "==> Waiting for vLLM /health (check /tmp/vllm_patram.log if slow during model download)"
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null; then
    echo "    vLLM is ready!"
    break
  fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM exited unexpectedly. Last 50 log lines:"
    tail -n 50 /tmp/vllm_patram.log
    exit 1
  fi
  sleep 5
done

export PATRAM_BACKEND=vllm
export PATRAM_MODEL="${MODEL}"
export VLLM_BASE_URL="http://127.0.0.1:${PORT}/v1"
export VLLM_API_KEY="EMPTY"
export PATRAM_REQUEST_LOGPROBS="true"

mkdir -p "${OUT_BASE}"

echo "==> [1/3] Running synthetic 70-doc stress suite"
python3 -m eval.run_eval --suite synthetic --backend vllm --max-samples 70 --out-dir "${OUT_BASE}/synthetic"

echo "==> [2/3] Running public CORD-v2 validation suite (${CORD_SAMPLES} docs)"
python3 -m eval.run_eval --suite cord --backend vllm --max-samples "${CORD_SAMPLES}" --out-dir "${OUT_BASE}/cord"

echo "==> [3/3] Running public SROIE 2019 test suite (${SROIE_SAMPLES} docs)"
python3 -m eval.run_eval --suite sroie --backend vllm --max-samples "${SROIE_SAMPLES}" --out-dir "${OUT_BASE}/sroie"

echo "==> Generating 2-page submission PDF from real Patram 1.5 results"
python3 -m pip install -q reportlab
python3 scripts/build_writeup_pdf.py --results-dir "${OUT_BASE}" --out "${OUT_BASE}/PatramGuard_Presentation.pdf"

echo "==> Archiving all real evaluation artifacts to ${OUT_BASE}.zip"
python3 -c "import shutil; shutil.make_archive('${OUT_BASE}', 'zip', '${OUT_BASE}')"

echo "DONE! Download ${OUT_BASE}.zip and inspect:"
ls -lh "${OUT_BASE}.zip" "${OUT_BASE}/synthetic" "${OUT_BASE}/cord" "${OUT_BASE}/sroie"
