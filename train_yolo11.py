#!/usr/bin/env python3 
import os 
import torch 
from ultralytics import YOLO 
from pathlib import Path 
 
def check_file_exists(file_path: str, file_type: str) -> None: 
    if not os.path.exists(file_path): 
        raise FileNotFoundError(f"{file_type} file not found at: {file_path}") 
 
def train_model(model: YOLO, data_yaml: str, save_dir: str = "runs\\detect\\monkey_yolo11_train") -> object: 
    print("Starting training...") 
    try: 
        results = model.train( 
            data=data_yaml, 
            epochs=100, 
            batch=16, 
            imgsz=640, 
            device=0 if torch.cuda.is_available() else "cpu", 
            name=save_dir, 
            patience=20, 
            optimizer="AdamW", 
            lr0=0.001, 
            augment=True 
        ) 
        print("Training completed. Models saved as best.pt and last.pt.") 
        return results 
    except Exception as e: 
        print(f"Training failed: {e}") 
        raise 
 
# ... (Add the rest of the functions: validate_model, test_model, export_model, main) similarly. For brevity, copy the full script from previous response into a text editor and save as train_yolo11.py in the folder. 
