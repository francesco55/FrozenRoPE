#!/bin/bash -l
# Queue the remaining RQ4 overnight sweeps (LoRA Q/K + positional already done as rq4_lora_head).
# Run on an SCC LOGIN node from the FrozenRoPE checkout:
#
#   bash scripts/scc/queue_rq4_overnight.sh
#   bash scripts/scc/queue_rq4_overnight.sh --dry-run
#
# Then:  uv run python -m posext.pipeline status outputs/sweeps/rq4_*
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export POSEXT_ROOT="${POSEXT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh" >/dev/null
cd "$POSEXT_ROOT"

DRY=()
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY=(--dry-run)
fi

# peft required for LoRA cells
uv sync --extra lora >/dev/null

COMMON=(--metric passkey --no-ruler)

echo "=== 1/4 LoRA Q/K + tuned YaRN ==="
bash scripts/scc/pipeline.sh configs/rq4/lora_qk_yarn_tuned.yaml \
  --name rq4_lora_qk_yarn \
  --sweep lora.lr=1e-4,3e-4 \
  "${COMMON[@]}" "${DRY[@]}"

echo "=== 2/4 LoRA all-linear + PI x4 ==="
bash scripts/scc/pipeline.sh configs/rq4/lora_all_pi.yaml \
  --name rq4_lora_all_pi \
  --sweep lora.lr=1e-4,3e-4 \
  "${COMMON[@]}" "${DRY[@]}"

echo "=== 3/4 Full FT + tuned YaRN ==="
bash scripts/scc/pipeline.sh configs/rq4/fft_yarn_tuned.yaml \
  --name rq4_fft_yarn \
  --sweep train.lr=1e-5,3e-5,1e-4 \
  --train-hours 8 \
  "${COMMON[@]}" "${DRY[@]}"

echo "=== 4/4 Full FT + positional (head YaRN-init) ==="
bash scripts/scc/pipeline.sh configs/rq4/fft_temp_head_yarn.yaml \
  --name rq4_fft_pos \
  --sweep train.lr_backbone=1e-5,3e-5 \
  --train-hours 8 \
  "${COMMON[@]}" "${DRY[@]}"

echo
echo "Queued (or dry-run). Already done earlier: rq4_lora_head (LoRA Q/K + positional)."
echo "Selection: val passkey@16k (--metric passkey)."
echo "Status:  uv run python -m posext.pipeline status outputs/sweeps/rq4_lora_qk_yarn"
echo "         uv run python -m posext.pipeline status outputs/sweeps/rq4_lora_all_pi"
echo "         uv run python -m posext.pipeline status outputs/sweeps/rq4_fft_yarn"
echo "         uv run python -m posext.pipeline status outputs/sweeps/rq4_fft_pos"
echo "Plots (after train/val/test finish):"
echo "  uv run --with matplotlib python -m posext.plot_training outputs/sweeps/rq4_* --name rq4"
echo "  -> outputs/plots/rq4/{loss,train_val,validation,test,grad_norm,compare}.png"
