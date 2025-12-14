# tune_params_full.py
import argparse
import itertools
import numpy as np
import torch
import torch.optim as optim
import os
import pandas as pd
import time
import copy
import gc
from datetime import datetime

# Import project modules
import transformer.Constants as Constants
from preprocess.Dataset import get_dataloader
from transformer.Models import FlowMatchingTHP
from main import train_epoch, eval_epoch, prepare_dataloader

def get_full_search_space():
    """
    Define the FULL parameter search space.
    WARNING: Total combinations = product of all list lengths.
    Reduce the lists if training takes too long.
    """
    search_space = {
        # --- 1. Model Architecture ---
        'd_model': [64, 128],            # Embedding dimension
        'd_inner_hid': [128, 256],       # FFN hidden dimension
        'n_layers': [2, 4],              # Number of transformer layers
        'n_head': [4],                   # Number of heads
        'dropout': [0.1, 0.2],           # Dropout rate

        # --- 2. Training Optimization ---
        'lr': [1e-3, 1e-4],              # Learning rate
        'batch_size': [16, 32],          # Batch size

        # --- 3. Loss Parameters ---
        'loss_lambda': [1.0, 5.0],       # Weight for type prediction loss

        # --- 4. Flow Matching Specifics ---
        'fm_sigma': [0.01, 0.1, 0.2],    # Noise variance
        
        # --- 5. Solver Settings (Validation only) ---
        'solver_method': ['euler', 'rk4'] # Euler is faster, RK4 is more precise
    }
    return search_space

def run_single_experiment(opt, search_id, total_configs):
    """
    Run a single experiment and return best validation loss/acc.
    """
    # Force garbage collection to free GPU memory
    torch.cuda.empty_cache()
    gc.collect()

    print(f"\n" + "="*60)
    print(f"[Config {search_id+1}/{total_configs}] Starting...")
    print(f"  Arch: L={opt.n_layers}, D={opt.d_model}, H={opt.d_inner_hid}, Head={opt.n_head}")
    print(f"  Train: LR={opt.lr}, Batch={opt.batch_size}, Lambda={opt.loss_lambda}, Drop={opt.dropout}")
    print(f"  Flow: Sigma={opt.fm_sigma}, Solver={opt.solver_method}")
    print("="*60)

    # 1. Reload data (re-loading needed if batch_size changes)
    trainloader, devloader, testloader, num_types = prepare_dataloader(opt)

    # 2. Init Model
    model = FlowMatchingTHP(num_types, opt)
    
    # Inject stats
    model.mean_log_data = getattr(opt, 'mean_log_data', 0)
    model.var_log_data = getattr(opt, 'var_log_data', 1)
    model.mean_data = getattr(opt, 'mean_data', 1)
    model.to(opt.device)

    optimizer = optim.Adam(model.parameters(), lr=opt.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

    best_loss = float('inf')
    best_acc = 0.0
    patience = 0
    max_patience = 5

    start_time = time.time()

    try:
        for epoch in range(1, opt.epoch + 1):
            # Train
            t_loss, _, _ = train_epoch(model, trainloader, optimizer, opt)
            
            # Validation (Loss only for speed)
            val_loss, val_acc = eval_epoch(model, devloader, False, opt)

            if val_loss < best_loss:
                best_loss = val_loss
                best_acc = val_acc
                patience = 0
            else:
                patience += 1

            if epoch % 5 == 0:
                print(f"    Epoch {epoch} | Loss: {val_loss:.4f} | Acc: {val_acc:.4f}")

            if patience >= max_patience:
                print(f"    [Early Stop] No improvement for {max_patience} epochs.")
                break
            
            scheduler.step()
            
    except RuntimeError as e:
        if 'out of memory' in str(e):
            print(f"    [OOM ERROR] GPU Out of Memory! Skipping this config.")
            return None, None
        else:
            raise e

    duration = time.time() - start_time
    print(f"  -> Finished in {duration:.1f}s | Best Loss: {best_loss:.4f}")
    
    return best_loss, best_acc

def main():
    parser = argparse.ArgumentParser()
    
    # Required paths
    parser.add_argument('-data', required=True)
    parser.add_argument('-normalize', type=str, default='log')
    
    # Fixed params
    parser.add_argument('-d_k', type=int, default=16)
    parser.add_argument('-d_v', type=int, default=16)
    parser.add_argument('-d_latent', type=int, default=16)
    parser.add_argument('-epoch', type=int, default=30)
    parser.add_argument('-seed', type=int, default=2023)
    parser.add_argument('-save_result_dir', type=str, default='./search_results')
    
    # Compatibility placeholders
    parser.add_argument('-eval_quantile_step', type=float, default=0.05)
    parser.add_argument('-n_samples', type=int, default=1) 
    
    args, unknown = parser.parse_known_args()
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. Get Search Space
    search_space = get_full_search_space()
    
    keys, values = zip(*search_space.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    total_configs = len(combinations)

    print(f"==================================================")
    print(f"  Grid Search Started")
    print(f"  Data Path: {args.data}")
    print(f"  Total Configs: {total_configs}")
    print(f"  Results Dir: {args.save_result_dir}")
    print(f"==================================================")
    
    if not os.path.exists(args.save_result_dir):
        os.makedirs(args.save_result_dir)
        
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    dataset_name = os.path.basename(args.data.rstrip('/'))
    csv_file = f"{args.save_result_dir}/search_{dataset_name}_{timestamp}.csv"
    
    global_best_loss = float('inf')
    
    # 2. Loop
    for i, params in enumerate(combinations):
        current_opt = copy.deepcopy(args)
        
        for k, v in params.items():
            setattr(current_opt, k, v)
            
        best_loss, best_acc = run_single_experiment(current_opt, i, total_configs)
        
        if best_loss is None:
            continue
            
        result_entry = params.copy()
        result_entry['best_val_loss'] = best_loss
        result_entry['best_val_acc'] = best_acc
        
        df_new = pd.DataFrame([result_entry])
        if not os.path.isfile(csv_file):
            df_new.to_csv(csv_file, index=False)
        else:
            df_new.to_csv(csv_file, mode='a', header=False, index=False)
            
        if best_loss < global_best_loss:
            global_best_loss = best_loss
            print(f"  >>> New Best Model Found! Saving params...")
            with open(f"{args.save_result_dir}/best_params_{dataset_name}.txt", "w") as f:
                f.write(str(params))

    print(f"\nSearch Finished. Results saved to: {csv_file}")
    
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        df_sorted = df.sort_values(by='best_val_loss', ascending=True)
        print("\nTop 5 Parameter Configurations:")
        print(df_sorted.head(5).to_string(index=False))

if __name__ == '__main__':
    main()