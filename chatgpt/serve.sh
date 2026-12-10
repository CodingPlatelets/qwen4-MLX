#!/bin/zsh
set -euo pipefail

project="${0:A:h:h}"
models="${QWEN4_MODELS_DIR:-${project:h}/models}"
models="${models:A}"
if [[ -f "$models/qwen4-checkpoint/manifest.json" ]]; then
  models="$models/qwen4-checkpoint"
fi
python="$project/mlx-vlm/.venv/bin/python"
model_id=qwen4-35b-a3b
draft_model="$models/qwen4-35b-a3b-mtp"
if [[ ! -x "$python" || ! -f "$models/$model_id/config.json" || ! -f "$draft_model/config.json" ]]; then
  print -u2 "Qwen4 requires $python and the base and MTP checkpoints in $models."
  exit 1
fi
if launchctl print "gui/$(id -u)/local.qwen4-mlx" >/dev/null 2>&1; then
  print -u2 "The wheel-based Qwen4 job is still registered. Unload it before starting the source service."
  exit 1
fi

ulimit -Sn 4096
export HF_HOME="$project/.hf"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export APC_ENABLED=1 APC_DISK_ENABLED=0
export QWEN4_MTP_STEP_TRACE="$project/run/mtp-profile-steps.jsonl"

server=(-m mlx_vlm.server)
if [[ -n "${QWEN4_METAL_CAPTURE_PATH:-}" ]]; then
  export MTL_CAPTURE_ENABLED=1
  export MLX_VLM_TOKEN_QUEUE_TIMEOUT=7200
  server=("$project/chatgpt/metal-capture-server.py")
elif [[ -n "${QWEN4_MTP_SWEEP_TENANT:-}" ]]; then
  server=("$project/chatgpt/benchmark-mtp-sweep.py" --serve)
fi

kv_scheme="${QWEN4_KV_QUANT_SCHEME:-nvfp4}"
if [[ "$kv_scheme" == none ]]; then
  kv_scheme=uniform
fi
kv_args=(
  --kv-quant-scheme "$kv_scheme"
  --qsa-indexer-kv-dtype "${QWEN4_QSA_INDEXER_KV_DTYPE:-fp8}"
)

# MLX-VLM exposes the --model argument as the public model ID.
cd -- "$models"
exec "$python" "${server[@]}" \
  --model "$model_id" --host 127.0.0.1 --port "${QWEN4_PORT:-18081}" \
  --draft-model "$draft_model" --draft-kind mtp \
  "${kv_args[@]}" \
  --max-kv-size "${QWEN4_MAX_KV_SIZE:-1048576}" --max-tokens 16384 \
  --prefill-step-size "${QWEN4_PREFILL_STEP_SIZE:-4096}" \
  --max-num-seqs "${QWEN4_MAX_NUM_SEQS:-2}" "$@"
