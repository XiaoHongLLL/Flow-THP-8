#!/bin/bash

# ==============================================
#    FTHP StackOverflow (SO) Evaluation Script
#    Based on: FTHP_so_log.sh
# ==============================================

# 切换到项目根目录
cd "$(dirname "$0")/../.."
echo "Working directory: $(pwd)"

# --- 1. 基础配置 ---
device=0
data=./data/data_so/fold1/
normalize=log               # 必须与训练脚本一致 (FTHP_so_log.sh 使用 log)

# --- 2. 模型架构 (必须与训练一致) ---
d_model=64
d_inner_hid=256
n_head=4
n_layers=4
d_k=16
d_v=16
dropout=0.1
loss_lambda=5.0             # 训练时的 lambda

# --- 3. Flow Matching 采样参数 ---
fm_sigma=0.1
solver_method=euler         # 保持与训练脚本一致
solver_step_size=0.05       # 20步
n_samples=100

# --- 4. 路径定义 ---
# 自动推导训练时保存的模型文件名
model_filename="so_fthp_benchmark_lambda_${loss_lambda}.pth"
load_path="./checkpoints/so/${model_filename}"
save_result="./results/so/eval_result_${model_filename%.*}"

# --- 5. 运行评估 ---
echo "----------------------------------------------------------------"
echo "Starting SO Evaluation..."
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
    -just_eval \
    -load_path_name "$load_path" \
    -save_result "$save_result" \
    -seed 2023