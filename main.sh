#!/usr/bin/env bash
set -euo pipefail

# ----------------------------
# Config
# ----------------------------
ENV_YML="environment.yml"
# environment.yml has a prefix, so the actual creation path will prioritize the prefix.
# (even if name: deepxplore exists, the prefix will be used if it exists)
ENV_NAME="deepxplore"

# training epochs (can be overridden by environment variables before execution)
LIGHT_EPOCHS="${LIGHT_EPOCHS:-80}"
HEAVY_EPOCHS="${HEAVY_EPOCHS:-100}"
SCRATCH_EPOCHS="${SCRATCH_EPOCHS:-120}"

# --- train-if-missing helper -----------------------------------------------
# If the target .h5 already exists and FORCE_TRAIN!=1, skip training.
# Usage: train_if_missing <preset_name> <epochs>
train_if_missing () {
  local name="$1"        # resnet50_light | resnet50_heavy | resnet50_scratch
  local epochs="$2"
  local out="trained_models/${name}.h5"

  mkdir -p trained_models

  if [[ -f "${out}" && "${FORCE_TRAIN:-0}" -ne 1 ]]; then
    echo "[SKIP] ${name}: found ${out}"
    return 0
  fi

  if [[ "${FORCE_TRAIN:-0}" -eq 1 ]]; then
    echo "[INFO] FORCE_TRAIN=1 → re-training ${name}"
  else
    echo "[INFO] ${name} not found → training..."
  fi

  python trainer.py --preset "${name}" --epochs "${epochs}"
}
# ---------------------------------------------------------------------------

# DeepXplore parameters
NUM_SEEDS="${NUM_SEEDS:-100}"
OUTPUT_DIR="${OUTPUT_DIR:-suspicious_results_3_models}"
REPORT_PATH="${REPORT_PATH:-report.json}"
STRATEGY="${STRATEGY:-random}"          # random | sequential
TRANSFORMATION="${TRANSFORMATION:-light}" # light | occlusion | blackout | none
OCCLUSION_SHAPE="${OCCLUSION_SHAPE:-8x8}"
DIFF_WEIGHT="${DIFF_WEIGHT:-0.5}"
COV_WEIGHT="${COV_WEIGHT:-0.01}"
STEP_SIZE="${STEP_SIZE:-0.01}"
MAX_ITERS="${MAX_ITERS:-50}"
COVER_TH="${COVER_TH:-0.4}"
TARGET_MODEL_INDEX="${TARGET_MODEL_INDEX:-0}"
STANDARDIZE_FLAG="${STANDARDIZE_FLAG:-}" # " --standardize" if you want to add, export STANDARDIZE_FLAG=" --standardize"

# ----------------------------
# Conda init
# ----------------------------
if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] conda is not in the PATH. Please install and initialize Anaconda/Miniconda first."
  exit 1
fi
eval "$(conda shell.bash hook)"

# ----------------------------
# Env create / update
# ----------------------------
if conda env list | grep -E "^(.*\s)?${ENV_NAME}\s" >/dev/null 2>&1; then
  echo "[INFO] existing environment (${ENV_NAME}) detected, updating..."
  conda env update -n "${ENV_NAME}" -f "${ENV_YML}" --prune
else
  echo "[INFO] creating new environment: ${ENV_YML}"
  conda env create -f "${ENV_YML}"
fi

# ----------------------------
# Activate
# ----------------------------
echo "[INFO] conda activate ${ENV_NAME}"
conda activate "${ENV_NAME}"

python --version
pip --version

# ----------------------------
# Train 3 models (FULL model .h5 saved)
# trainer.py CLI:
#   --preset {resnet50_light,resnet50_heavy,resnet50_scratch}
#   --epochs  [option: override the default epochs of the preset]
#   --output-dir [option: change the model save path]
# save path: trained_models/{name}.h5
# ----------------------------
echo "[INFO] Train / Skip by existence check (FORCE_TRAIN=${FORCE_TRAIN:-0})"
train_if_missing "resnet50_light"   "${LIGHT_EPOCHS}"
train_if_missing "resnet50_heavy"   "${HEAVY_EPOCHS}"
train_if_missing "resnet50_scratch" "${SCRATCH_EPOCHS}"

# ----------------------------
# Sanity check: check the existence of the model files
# ----------------------------
for f in trained_models/resnet50_heavy.h5 trained_models/resnet50_light.h5 trained_models/resnet50_scratch.h5; do
  if [[ ! -f "$f" ]]; then
    echo "[ERROR] model file not found: $f"
    exit 1
  fi
done

# ----------------------------
# Run DeepXplore
# --weights "name:path" (FULL keras model .h5 is loaded first)
# ----------------------------
echo "[INFO] Run DeepXplore"
python run_deepxplore.py \
  --weights "model_A:trained_models/resnet50_heavy.h5" \
  --weights "model_B:trained_models/resnet50_light.h5" \
  --weights "model_C:trained_models/resnet50_scratch.h5" \
  --num_seeds "${NUM_SEEDS}" \
  --output_dir "${OUTPUT_DIR}" \
  --report "${REPORT_PATH}" \
  --strategy "${STRATEGY}" \
  --transformation "${TRANSFORMATION}" \
  --occlusion_shape "${OCCLUSION_SHAPE}" \
  --diff_weight "${DIFF_WEIGHT}" \
  --coverage_weight "${COV_WEIGHT}" \
  --step_size "${STEP_SIZE}" \
  --max_iterations "${MAX_ITERS}" \
  --coverage_threshold "${COVER_TH}" \
  --target_model_index "${TARGET_MODEL_INDEX}"${STANDARDIZE_FLAG}

echo "[DONE] DeepXplore completed. Report: ${REPORT_PATH}, Samples dir: ${OUTPUT_DIR}"
