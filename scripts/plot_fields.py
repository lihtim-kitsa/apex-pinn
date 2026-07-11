#!/usr/bin/env python
"""Generate field plots from a trained APEX-PINN model."""

import argparse
import os
import sys
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import Config
from src.training.trainer import APEXTrainer
from src.evaluation.visualization import plot_field_contours

def parse_args():
    parser = argparse.ArgumentParser(description="Plot Fields from Trained Model")
    parser.add_argument("--config", type=str, required=True, help="Path to config")
    parser.add_argument("--arch", type=str, required=True, help="Architecture")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--output_dir", type=str, default="results/plots", help="Output directory")
    return parser.parse_args()

def main():
    args = parse_args()
    cfg = Config(args.config)
    cfg._data["architecture"]["name"] = args.arch
    
    # Initialize trainer to get model
    trainer = APEXTrainer(cfg)
    device = trainer.device
    
    # Load weights
    state_dict = torch.load(args.checkpoint, map_location=device, weights_only=True)
    trainer.model.load_state_dict(state_dict)
    trainer.model.eval()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Generate grid
    x_min, x_max = cfg._data["problem"]["domain"]["x"]
    y_min, y_max = cfg._data["problem"]["domain"]["y"]
    t_end = cfg._data["problem"]["time"]["t_end"]
    
    nx, ny = 100, 100
    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    X, Y = np.meshgrid(x, y)
    
    coords_np = np.vstack([X.flatten(), Y.flatten()]).T
    input_dim = cfg._data["architecture"]["input_dim"]
    
    coords = np.zeros((coords_np.shape[0], input_dim))
    coords[:, 0] = coords_np[:, 0]
    coords[:, 1] = coords_np[:, 1]
    if input_dim >= 3:
        coords[:, 2] = t_end
    if input_dim >= 4:
        coords[:, 3] = cfg._data["problem"]["physics"].get("Ha", 0.0)
    if input_dim >= 5:
        coords[:, 4] = cfg._data["problem"]["physics"].get("Ra", 0.0)
    if input_dim >= 6:
        coords[:, 5] = cfg._data["problem"]["physics"].get("Rem", 1.0)

    coords_tensor = torch.tensor(coords, dtype=torch.float32, device=device)
    coords_tensor.requires_grad = True
    
    # Forward pass
    fields = trainer.model(coords_tensor)
    
    # Detach for saving
    out_np = {}
    for k, v in fields.items():
        if isinstance(v, torch.Tensor):
            out_np[k] = v.detach().cpu().numpy().reshape(nx, ny)
            
    np.savez(os.path.join(args.output_dir, "predicted_fields.npz"), X=X, Y=Y, **out_np)
    print(f"Data saved to {args.output_dir}/predicted_fields.npz")
    
    # Plot using built-in function
    fig = plot_field_contours(coords_tensor, fields, nx=nx, ny=ny, save_dir=Path(args.output_dir), tag="predicted_fields")
    print(f"Plots saved to {args.output_dir}/predicted_fields.png/pdf")

if __name__ == "__main__":
    main()
