#!/bin/bash

# =================================================================
#  FTHP Grid Search Script (Fixed Path Logic)
#  - Fixes the "invalid file name" error by passing full path to -save_path
# =================================================================

# 1. Environment Setup
export CUDA_VISIBLE_DEVICES=0

# 2. Dataset Configuration
DATASET_NAME="so"
DATA_DIR="./data/data_so/fold1/"
NORMALIZE="log"  # 'log' for SO/Retweet
EPOCH=40
EVAL_EPOCH=5

# --- 3. Grid Search Space ---
SIGMA_LIST=(0.1 0.5 1.0)
LAMBDA_LIST=(1.0 5.0)
DROPOUT_LIST=(0.1)

# Fixed Model Parameters
D_MODEL=64
D_INNER=128
N_LAYER=4
N_HEAD=4

# Evaluation Parameters
N_SAMPLES=100
SOLVER="euler"

# =================================================================
#    Start Training Loop
# =================================================================

# Correctly switch to the project root directory
cd "$(dirname "$0")/.." || exit

echo "------------------------------------------------------------------"
echo "Current Working Directory: $(pwd)"
if [ ! -f "main.py" ]; then
    echo "[ERROR] main.py not found! Ensure script is in 'scripts/' folder."
    exit 1
fi
echo "------------------------------------------------------------------"

for sigma in "${SIGMA_LIST[@]}"; do
  for lam in "${LAMBDA_LIST[@]}"; do
    for drop in "${DROPOUT_LIST[@]}"; do

      # 1. Prepare Paths
      EXP_NAME="${DATASET_NAME}_sigma${sigma}_lam${lam}_drop${drop}"
      SAVE_DIR="./checkpoints/${DATASET_NAME}/"
      
      # [CRITICAL FIX]: Construct the FULL file path for saving
      # main.py expects -save_path to be the full filename, not a directory
      FULL_MODEL_PATH="${SAVE_DIR}${EXP_NAME}.pth"
      
      echo ">>> [START] Experiment: ${EXP_NAME}"
      
      # Create directory
      mkdir -p "$SAVE_DIR"
      mkdir -p "./results/${DATASET_NAME}/"

      # 2. Run Training
      # Note: We pass $FULL_MODEL_PATH to -save_path
      python main.py \
        -data "$DATA_DIR" \
        -normalize "$NORMALIZE" \
        -epoch "$EPOCH" \
        -eval_epoch "$EVAL_EPOCH" \
        -batch_size 16 \
        -lr 1e-3 \
        \
        -fm_sigma "$sigma" \
        -loss_lambda "$lam" \
        -dropout "$drop" \
        \
        -d_model "$D_MODEL" \
        -d_inner_hid "$D_INNER" \
        -n_layers "$N_LAYER" \
        -n_head "$N_HEAD" \
        -d_k 16 -d_v 16 \
        \
        -save_name "${EXP_NAME}" \
        -save_path "$FULL_MODEL_PATH" \
        -seed 2024

      # 3. Run Evaluation
      echo ">>> [EVAL] Evaluating: ${EXP_NAME} ..."
      
      RESULT_PATH="./results/${DATASET_NAME}/${EXP_NAME}_samples"

      # Note: We load using the same full path
      python main.py \
        -data "$DATA_DIR" \
        -normalize "$NORMALIZE" \
        -just_eval \
        -load_path_name "$FULL_MODEL_PATH" \
        -save_result "$RESULT_PATH" \
        \
        -fm_sigma "$sigma" \
        -loss_lambda "$lam" \
        -dropout "$drop" \
        \
        -d_model "$D_MODEL" \
        -d_inner_hid "$D_INNER" \
        -n_layers "$N_LAYER" \
        -n_head "$N_HEAD" \
        -d_k 16 -d_v 16 \
        \
        -n_samples "$N_SAMPLES" \
        -solver_method "$SOLVER" \
        -solver_step_size 0.05 \
        -eval_quantile_step 0.05

      echo ">>> [DONE] Experiment ${EXP_NAME} finished."
      echo "------------------------------------------------------------------"
      sleep 2

    done
  done
done

echo "[ALL FINISHED] Grid search complete."