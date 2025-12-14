#!/bin/bash

# ==============================================
#    FTHP Financial Evaluation Script
#    Based on: FTHP_financial.sh
# ==============================================

cd "$(dirname "$0")/../.."
echo "Working directory: $(pwd)"

# --- 1. 基础配置 ---
device=0
data=./data/data_bookorder/fold4/
normalize=log               # Financial 使用 log

# --- 2. 模型架构 ---
d_model=128                 # Financial 模型较大
d_inner_hid=2048            # MLP 维度很大
n_head=6
n_layers=6
d_k=64
d_v=64
dropout=0.1
loss_lambda=5.0             # lambda=5.0

# --- 3. Flow Matching 采样参数 ---
fm_sigma=0.1
solver_method=euler
solver_step_size=0.01       # 使用小步长
n_samples=100

# --- 4. 路径定义 ---
model_filename="financial_fthp_benchmark_lambda_${loss_lambda}.pth"
load_path="./checkpoints/financial/${model_filename}"
save_result="./results/financial/eval_result_${model_filename%.*}"

# --- 5. 运行评估 ---
echo "----------------------------------------------------------------"
echo "Starting Financial Evaluation..."
echo "Model: $load_path"
echo "Norm:  $normalize"
echo "----------------------------------------------------------------"

if [ ! -f "$load_path" ]; then
    echo "Error: Model file not found at $load_path"
    exit 1
fi

CUDA_VISIBLE_DEVICES=$device python main.py \
    -data $data \
    -normalize $normalize \
    -d_model $d_model \
    -d_inner_hid $d_inner_hid \
    -n_head $n_head \
    -n_layers $n_layers \
    -d_k $d_k \
    -d_v $d_v \
    -dropout $dropout \
    -loss_lambda $loss_lambda \
    -fm_sigma $fm_sigma \
    -solver_method $solver_method \
    -solver_step_size $solver_step_size \
    -n_samples $n_samples \
    -batch_size 1 \
    -just_eval \
    -load_path_name "$load_path" \
    -save_result "$save_result" \
    -seed 2023