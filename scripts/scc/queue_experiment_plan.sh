#!/bin/bash -l
# Queue the arms of Documentation/next_steps_plan.md (+ training-free baselines) with one
# protocol (decided 2026-12-02): one pipeline sweep per arm, each running
#   train (500 sequences, 1 epoch; in-training passkey @16k, 100 prompts)
#   -> validation: PG-19 PPL, passkey 500 per length, RULER validation 2,400 samples
#   -> select (default: val RULER average @16k) -> test on the winner: PPL 500 per length,
#      passkey 500 per length, RULER 12,000 samples.
# Run on an SCC LOGIN node from your checkout (projects/FrozenRoPE/<user>/FrozenRoPE). PREFIX is
# required: the queue date, e.g. d1214 (see Variables).
#
#   PREFIX=d1214 bash scripts/scc/queue_experiment_plan.sh --dry-run   # checks + qsub commands
#   PREFIX=d1214 bash scripts/scc/queue_experiment_plan.sh             # queue every default arm
#   PREFIX=d1214 ONLY=d1214_lora_qk_yarn,d1214_base_none bash scripts/scc/queue_experiment_plan.sh
#   # smoke one arm under a scratch prefix: other arguments go to every pipeline call
#   PREFIX=smoke ONLY=smoke_lora_qk_yarn bash scripts/scc/queue_experiment_plan.sh \
#       --sweep train.steps=20 --ruler-max-samples 5
#
# Then: uv run python -m posext.pipeline status outputs/sweeps/d1214_*
#       uv run python -m posext.tradeoff outputs/sweeps/d1214_*         # table for the figures
# Re-running is safe: finished work is skipped, killed jobs resume. A changed arm needs a new name.
#
# Variables:
#   GPU_TYPE            optional: pins every GPU job to one type. Default: unpinned, any Ampere+
#                       GPU with >= 40 GB (48 GB for the full-FT arms, set per arm below). GPU-hours
#                       are not a figure axis (team, 2026-12-03), so any card that fits is fine.
#                       `qgpus` lists SCC types.
#   METRIC              selection metric (default ruler; combined | ppl | passkey | ruler)
#   RULER_BATCH_TOKENS  batched RULER decoding budget (default 0 = batch size 1). The bf16 check
#                       of 2026-12-02 found equal scores but no speedup
#                       (1,237 s vs 1,260 s for 1,200 samples), so batching stays off.
#   ONLY                comma-separated arm names to queue (default: every arm not in OPTIONAL)
#   PREFIX              required sweep-name prefix: the date the runs were queued, e.g. PREFIX=d1214
#                       (d = no leading digit in SGE job names); keep that prefix when resubmitting a
#                       killed sweep, or it starts a new one. Older sweeps used xp / xpt3.
#   OPTIONAL            arms queued only when named in ONLY (default: the arms that train positional
#                       parameters together with LoRA or full FT, which are not in the report's tables)
#   DAROPE_TEMP_LR      lr selected for ${PREFIX}_darope_temp_4L; the native-L DaRoPE alternative runs
#                       at it only (no sweep) and is skipped while it is unset. E.g. after the main arms:
#                       DAROPE_TEMP_LR=1e-3 ONLY=d1214_darope_temp_native bash ...
#   SEEDS               seeds for the seed arms (default 1,2; seed 0 = the original sweep)
#   FFT_LR, DAROPE_LR   selected lrs of fft_yarn and darope_4L, for their seed arms (skipped while
#                       unset; darope_temp_4L's seed arm uses DAROPE_TEMP_LR)
#   DAROPE_PI_LR, DAROPE_TEMP_PI_LR, DAROPE_TEMP_YARN_LR   same, for the seed arms of darope_pi,
#                       darope_temp_pi and darope_temp_yarn
#
# Seed arms (next_steps_plan.md step 4): one sweep per arm and seed, ${PREFIX}_<arm>_s<seed>, at the
# lr the seed-0 sweep selected, no lr sweep and no RULER validation (nothing to select). E.g.
#   PREFIX=d1214 ONLY=d1214_pos_only_s1,d1214_pos_only_s2,d1214_lora_qk_yarn_s1,... bash ...
set -euo pipefail

if [[ -z "${PREFIX:-}" ]]; then
  echo "Set PREFIX to the queue date, e.g. PREFIX=d$(date +%m%d) (or the prefix of the sweeps you resubmit)." >&2
  exit 1
fi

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
OPTIONAL="${OPTIONAL:-${PREFIX}_lora_qk_pos,${PREFIX}_lora_all_pos,${PREFIX}_fft_pos}"

# ---------------------------------------------------------------------------------------------
# Arms: "name|config|extra pipeline args" (Documentation/next_steps_plan.md). Tuned YaRN for every
# LoRA / full-FT arm. Every config trains on the same data: 500 sequences of 16k, 1 epoch
# (data.max_sequences = train.steps = 500, batch 1), like configs/rq1/learned_freq_*.yaml.
# Tuned-YaRN init for learned positional params (as in the xpt3_* sweeps of 2026-12-03).
TUNED_INIT="--sweep pos.yarn.factor=4.0 --sweep pos.yarn.beta_fast=64.0 --sweep pos.yarn.beta_slow=2.0 --sweep pos.yarn.attention_factor=1.2"
ARMS=(
  # AdaRoPE. xp_pos_only used the configs' default-YaRN start at 1e-2 / 3e-2 and scored lower (val RULER@16k 42.5 / 35.1 vs 55.2).
  "${PREFIX}_pos_only|configs/rq4/pos_only_temp_head_yarn.yaml|--sweep train.lr=1e-3,3e-3 ${TUNED_INIT}"
  # One half of AdaRoPE alone: the other half's gradient is clipped to 0, so it stays at tuned YaRN. AdaRoPE's lr, no sweep.
  "${PREFIX}_freq_only|configs/rq4/pos_only_temp_head_yarn.yaml|--sweep train.clip_temp=0 --sweep train.lr=3e-3 ${TUNED_INIT}"
  "${PREFIX}_temp_only|configs/rq4/pos_only_temp_head_yarn.yaml|--sweep train.clip_freq=0 --sweep train.lr=3e-3 ${TUNED_INIT}"
  "${PREFIX}_lora_qk_yarn|configs/rq4/lora_qk_yarn_tuned.yaml|--sweep lora.lr=1e-4,3e-4"
  "${PREFIX}_lora_qk_pos|configs/rq4/lora_temp_head_yarn.yaml|--sweep lora.lr=1e-4,3e-4 --sweep train.lr=3e-3 ${TUNED_INIT}"  # as xpt3_lora_qk_pos; OPTIONAL
  "${PREFIX}_lora_all_yarn|configs/rq4/lora_all_yarn_tuned.yaml|--sweep lora.lr=1e-4,3e-4"
  "${PREFIX}_lora_all_pos|configs/rq4/lora_all_temp_head_yarn.yaml|--sweep lora.lr=1e-4,3e-4 --sweep train.lr=3e-3 ${TUNED_INIT}"  # as xpt3_lora_all_pos; OPTIONAL
  # Full FT with fp32 master weights (2026-12-14). 4-point grid: the bf16 runs froze large weights but
  # updated small ones fully, and 3e-5 won at the top edge every time (argues upward, 1e-4); real updates
  # at batch 1 with constant lr and no warmup may instead want less (3e-6). Training is ~20-30 min
  # (bf16 run: 19 min on an L40S), so the extra points cost mostly validation RULER.
  "${PREFIX}_fft_yarn|configs/rq4/fft_yarn_tuned.yaml|--sweep train.lr=3e-6,1e-5,3e-5,1e-4 --train-hours 4 --gpu-memory 48G"
  # fft_pos as in xpt3_fft_pos (tuned-YaRN init, positional lr 3e-3); in OPTIONAL (not in the trimmed set),
  # so it is queued only when named in ONLY.
  "${PREFIX}_fft_pos|configs/rq4/fft_temp_head_yarn.yaml|--sweep train.lr_backbone=3e-6,1e-5,3e-5,1e-4 --sweep train.lr=3e-3 ${TUNED_INIT} --train-hours 4 --gpu-memory 48G"
  # RQ3 DaRoPE (Documentation/next_steps_plan.md step 1), coordinate length 4L: published + ours
  # (temperature), swept; untrained DaRoPE (native L, train.steps = 0); one alternative at
  # darope_temp_4L's selected lr: native-L coordinate. (The tau = 1 alternative was dropped
  # 2026-12-15: the 4L arms cannot interpolate, so it would fail the same way.)
  "${PREFIX}_darope_4L|configs/rq3/darope_4L.yaml|--sweep train.lr=3e-4,1e-3,3e-3"
  "${PREFIX}_darope_temp_4L|configs/rq3/darope_temp_4L.yaml|--sweep train.lr=3e-4,1e-3,3e-3"
  "${PREFIX}_darope_init|configs/rq3/darope_init.yaml|"
  "${PREFIX}_darope_temp_native|configs/rq3/darope_temp_native.yaml|--sweep train.lr=${DAROPE_TEMP_LR:-UNSET}"
  # DaRoPE with a PI prior (2026-12-15): coordinate bounded at native L, prior over 4L, so init is
  # PI x4 on the slow bands. Lower lrs than 4L (there, >= 1e-3 scrambled positions inside 4k).
  "${PREFIX}_darope_pi|configs/rq3/darope_pi.yaml|--sweep train.lr=1e-4,3e-4,1e-3"
  "${PREFIX}_darope_temp_pi|configs/rq3/darope_temp_pi.yaml|--sweep train.lr=1e-4,3e-4,1e-3"
  "${PREFIX}_darope_pi_init|configs/rq3/darope_pi_init.yaml|"
  # As darope_temp_pi with YaRN's ramp on the fast bands (2026-12-15): init = tuned YaRN, so it needs
  # smaller updates than the PI-prior arms, whose lowest lr (1e-4) had the best val PPL.
  "${PREFIX}_darope_temp_yarn|configs/rq3/darope_temp_yarn.yaml|--sweep train.lr=1e-5,3e-5,1e-4,3e-4"
)
# Seed arms: "name|config|extra args" at the seed-0 sweep's selected lr; SEEDS are appended below.
SEED_ARMS=(
  "${PREFIX}_pos_only|configs/rq4/pos_only_temp_head_yarn.yaml|--sweep train.lr=3e-3 ${TUNED_INIT}"  # seed 0: xpt3_pos_only
  "${PREFIX}_lora_qk_yarn|configs/rq4/lora_qk_yarn_tuned.yaml|--sweep lora.lr=3e-4"                # seed 0: xp_lora_qk_yarn
  "${PREFIX}_lora_all_yarn|configs/rq4/lora_all_yarn_tuned.yaml|--sweep lora.lr=3e-4"              # seed 0: xp_lora_all_yarn
  "${PREFIX}_fft_yarn|configs/rq4/fft_yarn_tuned.yaml|--sweep train.lr=${FFT_LR:-UNSET} --train-hours 4 --gpu-memory 48G"
  "${PREFIX}_darope_4L|configs/rq3/darope_4L.yaml|--sweep train.lr=${DAROPE_LR:-UNSET}"
  "${PREFIX}_darope_temp_4L|configs/rq3/darope_temp_4L.yaml|--sweep train.lr=${DAROPE_TEMP_LR:-UNSET}"
  "${PREFIX}_darope_pi|configs/rq3/darope_pi.yaml|--sweep train.lr=${DAROPE_PI_LR:-UNSET}"
  "${PREFIX}_darope_temp_pi|configs/rq3/darope_temp_pi.yaml|--sweep train.lr=${DAROPE_TEMP_PI_LR:-UNSET}"
  "${PREFIX}_darope_temp_yarn|configs/rq3/darope_temp_yarn.yaml|--sweep train.lr=${DAROPE_TEMP_YARN_LR:-UNSET}"
)
SEEDS="${SEEDS:-1,2}"
# Training-free baselines: same validation and test protocol, no training.
BASELINES=(
  "${PREFIX}_base_none|configs/rq1/none.yaml|"
  "${PREFIX}_base_pi|configs/rq1/pi.yaml|"
  "${PREFIX}_base_yarn_tuned|configs/rq1/yarn_tuned.yaml|"
)

# Protocol shared by every arm (decisions of 2026-12-02).
RULER_BATCH_TOKENS="${RULER_BATCH_TOKENS:-0}"
COMMON=(
  --metric "${METRIC:-ruler}"
  --ruler-val --ruler-split-tasks
  --passkey-n-per-cell 100          # x 5 depths = 500 prompts per length (validation and test)
  --test-ppl-max-sequences 500      # PG-19 test: 555 / 1,154 / 2,358 chunks at 16k / 8k / 4k
)
[[ "$RULER_BATCH_TOKENS" != 0 ]] && COMMON+=(--ruler-max-batch-tokens "$RULER_BATCH_TOKENS")
# Seed arms: no RULER validation (one variant, nothing to select); passkey metric is a no-op.
COMMON_SEED=(
  --metric passkey --ruler-split-tasks
  --passkey-n-per-cell 100
  --test-ppl-max-sequences 500
)
[[ "$RULER_BATCH_TOKENS" != 0 ]] && COMMON_SEED+=(--ruler-max-batch-tokens "$RULER_BATCH_TOKENS")
# In-training validation: passkey at 16k only, 100 prompts (20 per depth). Trained arms only.
TRAIN_VAL=(--sweep "val.passkey_lengths=[16384]" --sweep val.passkey_n_per_cell=20)

# Unpinned by default; GPU_TYPE pins every job (a full-FT arm still needs a >= 48 GB type).
[[ -n "${GPU_TYPE:-}" ]] && COMMON+=(--gpu-type "$GPU_TYPE") && COMMON_SEED+=(--gpu-type "$GPU_TYPE")

# Expand the seed arms into one entry per seed.
SEED_ENTRIES=()
IFS=',' read -r -a _seeds <<<"$SEEDS"
for entry in "${SEED_ARMS[@]}"; do
  IFS='|' read -r name config extra <<<"$entry"
  for s in "${_seeds[@]}"; do SEED_ENTRIES+=("${name}_s${s}|${config}|${extra} --sweep seed=${s}"); done
done

# ---------------------------------------------------------------------------------------------
selected() {  # is this arm in ONLY (or is ONLY empty and the arm not OPTIONAL)?
  if [[ -z "${ONLY:-}" ]]; then
    [[ ",${OPTIONAL}," != *",$1,"* ]]
    return
  fi
  [[ ",${ONLY}," == *",$1,"* ]]
}

# Preflight: every selected config exists before anything is queued.
missing=0
for entry in "${ARMS[@]}" "${SEED_ENTRIES[@]}" "${BASELINES[@]}"; do
  IFS='|' read -r name config _ <<<"$entry"
  selected "$name" || continue
  if [[ ! -f "$config" ]]; then
    echo "missing config for $name: $config" >&2
    missing=1
  fi
done
if (( missing )); then
  echo "Nothing queued: write the missing configs or remove those arms." >&2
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
  if [[ "$extra" == *UNSET* ]]; then
    echo "=== skip $name: set DAROPE_TEMP_LR (darope_temp_4L's selected lr) ===" >&2
    continue
  fi
  echo "=== arm $name ($config) ==="
  # shellcheck disable=SC2086  # $extra is a list of flags
  bash scripts/scc/pipeline.sh "$config" --name "$name" $extra "${TRAIN_VAL[@]}" "${COMMON[@]}" "${PASS[@]}" "${DRY[@]}"
done
for entry in "${SEED_ENTRIES[@]}"; do
  IFS='|' read -r name config extra <<<"$entry"
  selected "$name" || continue
  if [[ "$extra" == *UNSET* ]]; then
    echo "=== skip $name: set the selected lr (FFT_LR / DAROPE_LR / DAROPE_TEMP_LR / DAROPE_PI_LR / DAROPE_TEMP_PI_LR / DAROPE_TEMP_YARN_LR) ===" >&2
    continue
  fi
  echo "=== seed arm $name ($config) ==="
  # shellcheck disable=SC2086
  bash scripts/scc/pipeline.sh "$config" --name "$name" $extra "${TRAIN_VAL[@]}" "${COMMON_SEED[@]}" "${PASS[@]}" "${DRY[@]}"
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
