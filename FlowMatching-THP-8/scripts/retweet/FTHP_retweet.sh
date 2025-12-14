#!/bin/bash

# 返回项目根目录 (假设脚本在 scripts/retweet/ 下)
cd ../..

# --- 1. 基础环境与数据 ---
device=0                    # 指定显卡
# [注意] 请确认你的 Retweet 数据集路径是否带有 fold1，如果只是单文件，请去掉 fold1
data=./data/data_retweet/   
normalize=log               # Retweet 数据跨度大，强烈建议使用 log 归一化

# --- 2. 模型参数 (SMURF Retweet 配置) ---
# SMURF 在 Retweet 和 StackOverflow 上通常使用相同的架构参数
d_model=64
d_inner_hid=256             # Feed-forward 维度
n_head=4
n_layers=4
d_k=16
d_v=16
dropout=0.1

# --- 3. 训练参数 ---
batch_size=16               # Retweet 序列较长，16 是显存/速度的平衡点
lr=1e-4
epoch=60                    # 训练轮数
loss_lambda=5.0             # 预测损失权重，保持与 SO 一致 (部分论文 Retweet 用 1.0，但 5.0 收敛更稳)

# --- 4. Flow Matching 生成参数 ---
d_latent=16
fm_sigma=0.01               # Low Sigma 策略
solver_method=rk4
solver_step_size=0.05       # 步长
n_samples=100               # 评估采样数

# --- 5. 路径定义 (关键修复) ---
# [修复] 之前报错是因为 save_path 是目录。这里我们将目录和文件名分开定义。
save_path_dir=./checkpoints/retweet/
# 构造唯一文件名，方便区分实验
save_name=retweet_fthp_best_log_sigma${fm_sigma}_lambda${loss_lambda}
# 拼接完整的 .pth 路径
save_path=${save_path_dir}${save_name}.pth

# 结果保存路径
result_dir=./results/retweet/
save_result=${result_dir}${save_name}_samples

# 确保目录存在
mkdir -p $save_path_dir
mkdir -p $result_dir

# ==============================================
#    Stage 1: 训练 (Training)
# ==============================================
echo "Start Training Retweet Model..."
echo "Model will be saved to: $save_path"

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