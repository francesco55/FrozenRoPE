#!/bin/bash -l
# Queue every arm of Documentation/1202ExperimentPlan.md (+ training-free baselines) with the
# protocol of Documentation/handoff.md: one pipeline sweep per arm, each running
#   train (500 sequences, 1 epoch; in-training passkey @16k, 100 prompts)
#   -> validation: PG-19 PPL, passkey 500 per length, RULER validation 2,400 samples
#   -> select (default: val RULER average @16k) -> test on the winner: PPL 500 per length,
#      passkey 500 per length, RULER 12,000 samples.
# Run on an SCC LOGIN node from the checkout you want to run (normally the shared one):
#
#   bash scripts/scc/queue_experiment_plan.sh --dry-run   # checks + qsub commands
#   bash scripts/scc/queue_experiment_plan.sh             # queue everything
#   ONLY=xp_lora_qk_yarn,xp_base_none bash scripts/scc/queue_experiment_plan.sh
#   # smoke one arm under a scratch prefix: other arguments go to every pipeline call
#   PREFIX=smoke ONLY=smoke_lora_qk_yarn bash scripts/scc/queue_experiment_plan.sh \
#       --sweep train.steps=20 --ruler-max-samples 5
#
# Then: uv run python -m posext.pipeline status outputs/sweeps/xp_*
#       uv run python -m posext.tradeoff outputs/sweeps/xp_*            # table for the figures
# Re-running is safe: finished work is skipped, killed jobs resume. A changed arm needs a new name.
#
# Variables:
#   GPU_TYPE            optional: pins every GPU job to one type. Default: unpinned, any Ampere+
#                       GPU with >= 40 GB (48 GB for the full-FT arms, set per arm below). GPU-hours
#                       are not a figure axis (team, 2026-12-03), so any card that fits is fine.
#                       `qgpus` lists SCC types.
#   METRIC              selection metric (default ruler; combined | ppl | passkey | ruler)
#   RULER_BATCH_TOKENS  batched RULER decoding budget (default 0 = batch size 1). The bf16 check
#                       of 2026-12-02 (handoff.md section 2) found equal scores but no speedup
#                       (1,237 s vs 1,260 s for 1,200 samples), so batching stays off.
#   ONLY                comma-separated arm names to queue (default: all)
#   PREFIX              sweep-name prefix (default xp); change it for a second protocol
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export POSEXT_ROOT="${POSEXT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh" >/dev/null
cd "$POSEXT_ROOT"

DRY=()
PASS=()  # extra pipeline flags for every arm (e.g. smoke overrides)
for arg in "$@"; do
  if [[ "$arg" == --dry-run ]]; then DRY=(--dry-run); else PASS+=("$arg"); fi
done
PREFIX="${PREFIX:-xp}"

# ---------------------------------------------------------------------------------------------
# Arms: "name|config|extra pipeline args". TO DECIDE BY THE IMPLEMENTER (handoff.md section 5):
#   - "YaRN or PI" for the LoRA / full-FT arms (one scheme for all, so the 3 x 2 comparison holds);
#   - which PosExt variant(s) to run alone and inside the combined arms;
#   - learning-rate grids and sweep keys (they differ between feature/rq4-lora and feat/rq4-full-ft);
# Every config must train on the same data: 500 sequences of 16k, 1 epoch (data.max_sequences =
# train.steps = 500, batch 1), like configs/rq1/learned_freq_*.yaml.
# LoRA / PosExt / FFT YAMLs live on feature/rq4-ruler-plan (merged from rq4-lora + ruler-eval-efficiency).
ARMS=(
  "${PREFIX}_pos_only|configs/rq4/pos_only_temp_head_yarn.yaml|--sweep train.lr=1e-2,3e-2"
  "${PREFIX}_lora_qk_yarn|configs/rq4/lora_qk_yarn_tuned.yaml|--sweep lora.lr=1e-4,3e-4"
  "${PREFIX}_lora_qk_pos|configs/rq4/lora_temp_head_yarn.yaml|--sweep lora.lr=1e-4,3e-4"
  "${PREFIX}_lora_all_yarn|configs/rq4/lora_all_yarn_tuned.yaml|--sweep lora.lr=1e-4,3e-4"
  "${PREFIX}_lora_all_pos|configs/rq4/lora_all_temp_head_yarn.yaml|--sweep lora.lr=1e-4,3e-4"
  "${PREFIX}_fft_yarn|configs/rq4/fft_yarn_tuned.yaml|--sweep train.lr=1e-5,3e-5 --train-hours 10 --gpu-memory 48G"
  "${PREFIX}_fft_pos|configs/rq4/fft_temp_head_yarn.yaml|--sweep train.lr_backbone=1e-5,3e-5 --train-hours 10 --gpu-memory 48G"
)
# Training-free baselines: same validation and test protocol, no training.
BASELINES=(
  "${PREFIX}_base_none|configs/rq1/none.yaml|"
  "${PREFIX}_base_pi|configs/rq1/pi.yaml|"
  "${PREFIX}_base_yarn_tuned|configs/rq1/yarn_tuned.yaml|"
)

# Protocol shared by every arm (handoff.md: decisions of 2026-12-02).
RULER_BATCH_TOKENS="${RULER_BATCH_TOKENS:-0}"
COMMON=(
  --metric "${METRIC:-ruler}"
  --ruler-val --ruler-split-tasks
  --passkey-n-per-cell 100          # x 5 depths = 500 prompts per length (validation and test)
  --test-ppl-max-sequences 500      # PG-19 test: 555 / 1,154 / 2,358 chunks at 16k / 8k / 4k
)
[[ "$RULER_BATCH_TOKENS" != 0 ]] && COMMON+=(--ruler-max-batch-tokens "$RULER_BATCH_TOKENS")
# In-training validation: passkey at 16k only, 100 prompts (20 per depth). Trained arms only.
TRAIN_VAL=(--sweep "val.passkey_lengths=[16384]" --sweep val.passkey_n_per_cell=20)

# Unpinned by default; GPU_TYPE pins every job (a full-FT arm still needs a >= 48 GB type).
[[ -n "${GPU_TYPE:-}" ]] && COMMON+=(--gpu-type "$GPU_TYPE")

# ---------------------------------------------------------------------------------------------
selected() {  # is this arm in ONLY (or is ONLY empty)?
  [[ -z "${ONLY:-}" ]] && return 0
  [[ ",${ONLY}," == *",$1,"* ]]
}

# Preflight: every selected config exists before anything is queued.
missing=0
for entry in "${ARMS[@]}" "${BASELINES[@]}"; do
  IFS='|' read -r name config _ <<<"$entry"
  selected "$name" || continue
  if [[ ! -f "$config" ]]; then
    echo "missing config for $name: $config" >&2
    missing=1
  fi
done
if (( missing )); then
  echo "Nothing queued: write the missing configs or remove those arms (see the TO DECIDE note)." >&2
  exit 1
fi

# LoRA arms need peft (the `lora` extra). --inexact: add it without uninstalling the other
# extras (a plain `uv sync --extra lora` removes lm-eval and RULER's nltk etc. from the venv).
if [[ ${#DRY[@]} -eq 0 ]] && grep -q '^lora *=' pyproject.toml 2>/dev/null; then
  uv sync --inexact --extra lora >/dev/null
fi

for entry in "${ARMS[@]}"; do
  IFS='|' read -r name config extra <<<"$entry"
  selected "$name" || continue
  echo "=== arm $name ($config) ==="
  # shellcheck disable=SC2086  # $extra is a list of flags
  bash scripts/scc/pipeline.sh "$config" --name "$name" $extra "${TRAIN_VAL[@]}" "${COMMON[@]}" "${PASS[@]}" "${DRY[@]}"
done
for entry in "${BASELINES[@]}"; do
  IFS='|' read -r name config extra <<<"$entry"
  selected "$name" || continue
  echo "=== baseline $name ($config) ==="
  # shellcheck disable=SC2086
  bash scripts/scc/pipeline.sh "$config" --name "$name" $extra "${COMMON[@]}" "${PASS[@]}" "${DRY[@]}"
done

echo
echo "Status:   uv run python -m posext.pipeline status outputs/sweeps/${PREFIX}_*"
echo "Tradeoff: uv run python -m posext.tradeoff outputs/sweeps/${PREFIX}_*   (after the test stages)"
