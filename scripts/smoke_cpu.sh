#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}

run_cli() {
  "$PYTHON_BIN" -m aiinfra_e2e.cli "$@"
}

TMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/aiinfra-e2e-smoke.XXXXXX")
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

RUN_ROOT=${CPU_SMOKE_RUN_ROOT:-$REPO_ROOT/artifacts/runs}
TRACKING_URI=${CPU_SMOKE_TRACKING_URI:-$REPO_ROOT/mlruns}
TRAIN_RUN_NAME=${CPU_SMOKE_RUN_NAME:-cpu-smoke-script}
EVAL_RUN_NAME=${CPU_SMOKE_EVAL_RUN_NAME:-offline-eval-smoke-script}
EVAL_EXPERIMENT=${CPU_SMOKE_EVAL_EXPERIMENT:-cpu-smoke-eval}
ENV_OUT=${CPU_SMOKE_ENV_OUT:-$REPO_ROOT/artifacts/env}

# Limit CPU and offline settings to this script and its child processes.
export CUDA_VISIBLE_DEVICES= AIINFRA_E2E_CPU_SMOKE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$TMP_DIR/hf" HF_DATASETS_CACHE="$TMP_DIR/datasets"
export MLFLOW_DISABLE_TELEMETRY=true
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} TOKENIZERS_PARALLELISM=false

printf '==> Validating checked-in configs\n'
run_cli data --config "$REPO_ROOT/configs/data/alpaca_zh_51k.yaml"
run_cli train --config "$REPO_ROOT/configs/train/qwen2p5_7b_qlora_ddp4.yaml"
run_cli eval --config "$REPO_ROOT/configs/eval/offline.yaml"
run_cli loadtest --config "$REPO_ROOT/configs/serve/loadtest.yaml"
run_cli env report --out "$ENV_OUT"

printf '==> Running minimal CPU training + offline eval pipeline\n'
export TMP_DIR RUN_ROOT TRACKING_URI TRAIN_RUN_NAME EVAL_RUN_NAME EVAL_EXPERIMENT
"$PYTHON_BIN" "$SCRIPT_DIR/smoke_cpu.py"

printf 'CPU smoke completed successfully.\n'
