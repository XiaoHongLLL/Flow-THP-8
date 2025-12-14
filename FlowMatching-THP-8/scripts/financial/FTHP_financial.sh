#!/bin/bash
# Financial (BookOrder) Benchmark Script

cd ../..

# --- 1. 配置 ---
device=0
data=./data/data_bookorder/fold4/
normalize=log

# 模型参数
d_model=128
# [重要] Financial 数据集需要更大的 hidden dim
d_inner_hid=2048
n_head=6
n_layers=6
d_k=64
d_v=64
dropout=0.1

# 训练参数
epoch=40
batch_size=1  # 原版为 1，显存允许建议加大
lr=1e-4
loss_lambda=5.0

# Flow 参数
d_latent=16
fm_sigma=0.1
solver_method=euler
solver_step_size=0.01
n_samples=100

# 路径
save_path_dir=./checkpoints/financial/
save_name=financial_fthp_benchmark_lambda_${loss_lambda}
save_path=${save_path_dir}${save_name}.pth
result_dir=./results/financial/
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