import os
import torch
import yaml
import glob
import numpy as np
from ultralytics import YOLO
from pathlib import Path
from yolo import kfold_train, plot_graph_kfold

DATASET_ROOT_PATH = Path('.') 

# List of directories to search
image_dirs = [
    DATASET_ROOT_PATH / 'train' / 'images',
    DATASET_ROOT_PATH / 'valid' / 'images'
]

all_image_paths = []

for img_dir in image_dirs:
    all_image_paths.extend(glob.glob(str(img_dir / '*.jpg'), recursive=False))
    all_image_paths.extend(glob.glob(str(img_dir / '*.png'), recursive=False))

all_image_paths = sorted(list(set(all_image_paths)))
array_image_paths = np.array(all_image_paths) 

if not all_image_paths:
    print("\n--- CRITICAL ERROR ---")
    print("No images found. Ensure you are running the script from the 'harmful_yolo' directory.")
    exit()
try:
    with open(DATASET_ROOT_PATH / 'data.yaml', 'r') as f:
        data_config = yaml.safe_load(f)
    NC = data_config['nc']
    NAMES = data_config['names']
except FileNotFoundError:
    print("Error: 'data.yaml' not found. Ensure the script is running in the 'harmful_yolo' directory.")
    exit()

model_weights = 'yolov8n.pt' 
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(device)
n_splits = 5

kfold_data = kfold_train(
    model_weights=model_weights, 
    device=device, 
    X=array_image_paths, 
    nc=NC, 
    names=NAMES,
    n_splits=n_splits,
    epochs=200,
    batch=16
)

plot_graph_kfold(kfold_data)
