import numpy as np
import os
import math 
import matplotlib.pyplot as plt
import pandas as pd
from ultralytics import YOLO
from pathlib import Path
from sklearn.model_selection import KFold

DATASET_ROOT_PATH = Path('.') 

def kfold_train(model_weights: str, device, X: np.ndarray, nc: int, names: list, n_splits=5, epochs=50, batch=16):
    print(f"Total images found: {len(X)}")
    print(f"Starting {n_splits}-Fold Cross-Validation...")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    TEST_SET_PATH = str(DATASET_ROOT_PATH / 'test' / 'images')

    all_fold_evaluators = []
    fold_results_summary = {}

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        fold_name = f'fold_{fold + 1}'
        print(f"\n--- Starting {fold_name}/{n_splits} ---")

        model_fold = YOLO(model_weights) 
        model_fold.to(device)
    
        train_paths = X[train_idx]
        val_paths = X[val_idx]
    
        # Save the absolute paths to temporary .txt files
        fold_dir = DATASET_ROOT_PATH / 'kfold_configs' / f'fold_{fold+1}'
        fold_dir.mkdir(parents=True, exist_ok=True)
    
        train_txt_path = fold_dir / 'train.txt'
        val_txt_path = fold_dir / 'val.txt'

        abs_train_paths = [str(Path(p).resolve()) for p in train_paths]
        abs_val_paths = [str(Path(p).resolve()) for p in val_paths]

        with open(train_txt_path, 'w') as f:
            f.write('\n'.join(abs_train_paths))
        with open(val_txt_path, 'w') as f:
            f.write('\n'.join(abs_val_paths))

        # Create the fold-specific data.yaml
        fold_yaml_content = f"""
# Custom YAML for {fold_name}
path: {DATASET_ROOT_PATH.resolve()} 
train: {train_txt_path.resolve()} 
val: {val_txt_path.resolve()}
test: {TEST_SET_PATH} # Held-out test set
        
# Class information
nc: {nc}
names: {names}
"""
        fold_yaml_path = fold_dir / 'data.yaml'
        with open(fold_yaml_path, 'w') as f:
            f.write(fold_yaml_content)
    
        model_fold.train(
            data=str(fold_yaml_path.resolve()), 
            epochs=epochs, 
            imgsz=640,
            batch=batch,
            project='kfold_runs',
            name=fold_name,
            device=device,
            val=True # Ensure validation runs during training
        )

        metrics = model_fold.val(data=str(fold_yaml_path.resolve()), device=device)

        p = metrics.box.p
        r = metrics.box.r
        f1 = round((2 * p * r) / (p + r + 1e-6), 4)
        
        all_fold_evaluators.append(metrics)
        fold_results_summary[fold_name] = {
            'mAP50': round(metrics.box.map50, 4),
            'mAP50-95': round(metrics.box.map, 4),
            'precision': round(metrics.box.p, 4),
            'recall': round(metrics.box.r, 4),
            'f1_score': f1,
        }

    print("\nK-Fold Cross-Validation completed!")
    print("\n--- Fold Summary ---")
    print(fold_results_summary)
    
    return {
        'evaluators': all_fold_evaluators,
        'summary': fold_results_summary
    }

def plot_graph_kfold(kfold_data: dict):
    summary_df = pd.DataFrame.from_dict(kfold_data['summary'], orient='index')
    summary_df.index.name = 'Fold'

    print("\n--- K-Fold Metrics Summary ---")
    print(summary_df)

    mean_metrics = summary_df.mean()
    std_metrics = summary_df.std()

    print("\n--- Average Metrics ---")
    print(f"Mean mAP50: {mean_metrics['mAP50']:.4f} +/- {std_metrics['mAP50']:.4f}")
    print(f"Mean mAP50-95: {mean_metrics['mAP50-95']:.4f} +/- {std_metrics['mAP50-95']:.4f}")


    # 3. Plotting the mAP50 results per fold
    plt.figure(figsize=(10, 6))

    summary_df['mAP50'].plot(
        kind='bar', 
        capsize=5, 
        color='skyblue'
    )

    # Draw a line for the average mAP50
    plt.axhline(mean_metrics['mAP50'], color='red', linestyle='--', label=f'Average mAP50: {mean_metrics["mAP50"]:.4f}')

    plt.title('Validation mAP@0.5 Across K-Folds')
    plt.xlabel('Fold Number')
    plt.ylabel('mAP@0.5')
    plt.xticks(rotation=0)
    plt.legend()
    plt.grid(axis='y', linestyle=':')
    plt.tight_layout()
    SAVE_FILE_NAME_1 = 'kfold_map50_results.png'
    plt.savefig(SAVE_FILE_NAME_1) 
    print(f"\nPlot saved successfully as: {os.path.abspath(SAVE_FILE_NAME_1)}")


    # --- PLOT 2: mAP@0.5:0.95 (New Plot) ---
    plt.figure(figsize=(10, 6))

    summary_df['mAP50-95'].plot(
        kind='bar', 
        capsize=5, 
        color='lightcoral' # Use a different color
    )

    # Draw a line for the average mAP50-95
    plt.axhline(mean_metrics['mAP50-95'], color='darkred', linestyle='--', label=f'Average mAP50-95: {mean_metrics["mAP50-95"]:.4f}')

    plt.title('Validation mAP@0.5:0.95 Across K-Folds')
    plt.xlabel('Fold Number')
    plt.ylabel('mAP@0.5:0.95')
    plt.xticks(rotation=0)
    plt.legend()
    plt.grid(axis='y', linestyle=':')
    plt.tight_layout()
    SAVE_FILE_NAME_2 = 'kfold_map50-95_results.png'
    plt.savefig(SAVE_FILE_NAME_2) 
    print(f"\nPlot saved successfully as: {os.path.abspath(SAVE_FILE_NAME_2)}")

    # --- PLOT 3: F1 Score ---
    plt.figure(figsize=(10, 6))

    summary_df['f1_score'].plot(
        kind='bar', 
        capsize=5, 
        color='darkgreen' # New color for F1 score
    )

    # Draw a line for the average F1 Score
    plt.axhline(mean_metrics['f1_score'], color='blue', linestyle='--', label=f'Average F1 Score: {mean_metrics["f1_score"]:.4f}')

    plt.title('Validation F1 Score Across K-Folds')
    plt.xlabel('Fold Number')
    plt.ylabel('F1 Score')
    plt.xticks(rotation=0)
    plt.legend()
    plt.grid(axis='y', linestyle=':')
    plt.tight_layout()
    SAVE_FILE_NAME_3 = 'kfold_f1_score_results.png'
    plt.savefig(SAVE_FILE_NAME_3) 
    print(f"Plot saved successfully as: {os.path.abspath(SAVE_FILE_NAME_3)}")

    plt.show()