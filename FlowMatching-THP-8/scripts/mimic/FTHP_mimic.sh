#!/bin/bash
# Mimic Benchmark Script

cd ../..

# --- 1. 配置 ---
device=1
data=./data/data_mimic/fold1/
normalize=normal

# 模型参数
d_model=64
d_inner_hid=256
n_head=3
n_layers=3
d_k=16
d_v=16
dropout=0.1

# 训练参数
epoch=40
batch_size=16  # FTHP 可适当增大 Batch 加速，原版为 1
lr=1e-4
# [重要] 对齐 SMURF 的 3.0
loss_lambda=3.0

# Flow 参数
d_latent=16
fm_sigma=0.1
solver_method=euler
solver_step_size=0.01  # Mimic 数据较敏感，保持小步长
n_samples=100

# 路径
save_path_dir=./checkpoints/mimic/
save_name=mimic_fthp_benchmark_lambda_${loss_lambda}
save_path=${save_path_dir}${save_name}.pth
result_dir=./results/mimic/
save_result=${result_dir}${save_name}_samples

mkdir -p $save_path_dir
mkdir -p $result_dir

# --- Stage 1: Training ---
echo "Start Training..."
CUDA_VISIBLE_DEVICES=$device python main.py \
    -data $data \
    -normalize $normalize \
    -d_model $d_model \
    -d_inner_hid $d_inner_hid \
    -n_head $n_head -n_layers $n_layers \
    -d_k $d_k -d_v $d_v -dropout $dropout \
    -batch_size $batch_size \
    -epoch $epoch \
    -lr $lr \
    -loss_lambda $loss_lambda \
    -fm_sigma $fm_sigma \
    -solver_method $solver_method \
    -solver_step_size $solver_step_size \
    -n_samples $n_samples \
    -save_path $save_path \
    -eval_epoch 100 \
    -seed 2023

# --- Stage 2: Evaluation ---
echo "Start Evaluation..."
CUDA_VISIBLE_DEVICES=$device python main.py \
    -data $data \
    -normalize $normalize \
    -d_model $d_model \
    -d_inner_hid $d_inner_hid \
    -n_head $n_head -n_layers $n_layers \
    -d_k $d_k -d_v $d_v -dropout $dropout \
    -loss_lambda $loss_lambda \
    -fm_sigma $fm_sigma \
    -solver_method $solver_method \
    -solver_step_size $solver_step_size \
    -n_samples $n_samples \
    -just_eval \
    -load_path_name $save_path \
    -save_result $save_result \
    -seed 2023