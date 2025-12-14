#!/bin/bash



cd ../..

# --- 1. 基础环境与数据 ---
device=0                    # 指定显卡
data=./data/data_so/fold1/  # 数据集 (StackOverflow)
normalize=log               # FTHP 推荐使用 log 归一化 (SMURF 只有 None/log/normal, log 表现通常更好)

# --- 2. 模型参数 (对齐 SMURF-THP 配置) ---
# SMURF: d_model=64, d_inner=256, n_head=4, n_layers=4
d_model=64
d_inner_hid=256             # [修改] 对齐 SMURF 的 d_inner=256
n_head=4
n_layers=4
d_k=16
d_v=16
dropout=0.1

# --- 3. 训练参数 ---
# SMURF: epoch=60, loss_lambda=5, lr=1e-4
batch_size=16               # 显存允许可稍微调大，SMURF是4，FTHP可以用16加速
lr=1e-4
epoch=60
loss_lambda=5.0             # [修改] 对齐 SMURF 的 loss_lambda=5

# --- 4. Flow Matching 生成参数 ---
# (这是 FTHP 特有的，保持原优选参数即可)
d_latent=16
fm_sigma=0.01
solver_method=rk4
solver_step_size=0.05       # 20步采样
n_samples=100               # 评估采样数

# --- 5. 路径定义 ---
save_path_dir=./checkpoints/so/
save_name=so_fthp_benchmark_lambda_${loss_lambda}
save_path=${save_path_dir}${save_name}.pth

# 结果保存路径
result_dir=./results/so/
save_result=${result_dir}${save_name}_samples

# 确保目录存在
mkdir -p $save_path_dir
mkdir -p $result_dir

# ==============================================
#    Stage 1: 训练 (Training)
# ==============================================
echo "Start Training..."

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

# ==============================================
#    Stage 2: 评估 (Evaluation)
# ==============================================
echo "Start Evaluation (Loading best model)..."

# 使用 -just_eval 模式，并传入 -load_path_name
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
    -load_path_name $save_path \
    -save_result $save_result \
    -seed 2023