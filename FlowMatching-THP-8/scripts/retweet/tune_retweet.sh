#!/bin/bash
cd ../..

# Basic Config
device=0
data=./data/data_retweet/
normalize=log
load_path=./checkpoints/retweet/retweet_fthp_best_log_sigma0.01_lambda5.0.pth

echo "========================================================"
echo "Starting Sigma Tuning (Pure English Version)"
echo "Goal: Find Sigma where CS < 0.05"
echo "========================================================"

# Loop through Sigma values
for sigma in 0.01 0.05 0.1 0.2 0.3 0.5 0.8 1.0
do
    echo "------------------------------------------------"
    echo "Running with fm_sigma = $sigma ..."
    
    # Run evaluation (hiding logs, only saving csv)
    CUDA_VISIBLE_DEVICES=$device python main.py \
        -data $data \
        -normalize $normalize \
        -d_model 64 -d_inner_hid 256 -n_head 4 -n_layers 4 \
        -d_k 16 -d_v 16 -dropout 0.1 \
        -loss_lambda 5.0 \
        -n_samples 100 \
        -solver_method rk4 \
        -solver_step_size 0.05 \
        -fm_sigma $sigma \
        -just_eval \
        -load_path_name $load_path \
        -save_result ./results/retweet/tuning_sigma_${sigma} \
        -seed 2023 > /dev/null 2>&1
        
    echo "-> Done sigma=$sigma"
done

echo ""
echo "========================================================"
echo "Analysis: Sorting Results by Calibration Score (CS)..."
echo "========================================================"

# Python Analysis Script (Pure English)
python3 -c "
import pandas as pd
import glob
import os

# Find all result files
all_files = glob.glob('./results/retweet/tuning_sigma_*_results.csv')
df_list = []

for f in all_files:
    try:
        df = pd.read_csv(f)
        # Extract sigma from filename: tuning_sigma_0.5_results.csv
        parts = os.path.basename(f).split('_')
        # parts[2] should be the sigma value
        sigma = float(parts[2]) 
        df['Sigma'] = sigma
        df_list.append(df)
    except Exception as e:
        print(f'Error reading {f}: {e}')

if df_list:
    # Sort by CS (ascending) because lower CS is better
    full = pd.concat(df_list).sort_values('CS')
    
    print('\nTop Results (Sorted by Best Calibration):')
    print('-' * 80)
    print(full[['Sigma', 'CS', 'CRPS', 'IL', 'Acc']].to_string(index=False))
    print('-' * 80)
    
    best = full.iloc[0]
    print(f'\n[Recommendation] Best Sigma: {best.Sigma}')
    print(f'CS: {best.CS:.4f} | CRPS: {best.CRPS:.4f} | Acc: {best.Acc:.4f}')
else:
    print('No result files found in ./results/retweet/')
"