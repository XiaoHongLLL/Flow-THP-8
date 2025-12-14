#!/bin/bash

# ==============================================
#    FTHP Retweet Evaluation Script
# ==============================================

# 1. 切换到项目根目录
# 假设脚本位于 scripts/retweet/ 目录下
cd "$(dirname "$0")/../.."
echo "Working directory: $(pwd)"

# 2. 基础配置
device=0                    # 指定显卡 ID
data=./data/data_retweet/   # 数据集路径
normalize=log               # 【重要】必须与训练时一致，且配合修改后的 Utils.py

# 3. 模型架构参数 (必须与训练时完全一致)
d_model=64
d_inner_hid=256
n_head=4
n_layers=4
d_k=16
d_v=16
dropout=0.1
loss_lambda=5.0             # 训练时使用的 lambda

# 4. Flow Matching 采样参数
# 评估时可以调整 solver_step_size 来平衡速度和精度
# step_size=0.05 (20步) 通常足够，如果追求极致精度可改为 0.01 (100步)
fm_sigma=0.01
solver_method=rk4           # 推荐 rk4 或 euler
solver_step_size=0.05       
n_samples=100               # 采样路径数量，越多越准但越慢

# 5. 模型加载路径
# 这里指向您刚才训练生成的模型文件名
# 如果您更改了训练脚本中的 save_name，请同步修改这里
model_filename="retweet_fthp_best_log_sigma${fm_sigma}_lambda${loss_lambda}.pth"
load_path="./checkpoints/retweet/${model_filename}"

# 结果保存路径
save_result="./results/retweet/eval_result_${model_filename%.*}"

# 检查模型文件是否存在
if [ ! -f "$load_path" ]; then
    echo "Error: Model file not found at $load_path"
    exit 1
fi

# ==============================================
#    运行评估
# ==============================================
echo "----------------------------------------------------------------"
echo "Starting Evaluation..."
echo "Model:      $load_path"
echo "Normalize:  $normalize (Ensure Utils.py is patched for relative error)"
echo "Solver:     $solver_method (step=$solver_step_size)"
echo "----------------------------------------------------------------"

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

echo "----------------------------------------------------------------"
echo "Evaluation Finished."
echo "Results saved to directory: ./results/retweet/"
echo "----------------------------------------------------------------"