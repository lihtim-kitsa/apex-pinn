#!/usr/bin/env python
"""Run a single APEX-PINN benchmark experiment.

Usage
-----
    python scripts/run_benchmark.py --config configs/benchmark_b1.yaml --arch mlp
    python scripts/run_benchmark.py --config configs/benchmark_b4.yaml --arch kan --epochs 5000
"""

from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path

# Fix for OpenMP duplicate lib issue on Windows/Anaconda
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import Config
from src.utils.seed import set_seed
from src.training.trainer import APEXTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="APEX-PINN Benchmark Runner")
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--arch", type=str, default=None,
        choices=["mlp", "kan", "transformer"],
        help="Override architecture name.",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override number of training epochs.",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override random seed.",
    )
    parser.add_argument(
        "--no-hard-constraints", action="store_true",
        help="Disable hard constraints (for ablation).",
    )
    parser.add_argument(
        "--no-adaptive", action="store_true",
        help="Disable adaptive collocation (for ablation).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(args.config)

    # Apply CLI overrides
    if args.arch is not None:
        cfg._data["architecture"]["name"] = args.arch
    if args.epochs is not None:
        cfg._data["training"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg._data["training"]["seed"] = args.seed
    if args.no_hard_constraints:
        cfg._data["hard_constraints"]["enabled"] = False
        cfg._data["hard_constraints"]["div_free_velocity"] = False
        cfg._data["hard_constraints"]["div_free_B"] = False
    if args.no_adaptive:
        cfg._data["collocation"]["adaptive"]["enabled"] = False

    # Run
    trainer = APEXTrainer(cfg)
    summary = trainer.train()

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k}: {v}")
        
    # Generate Plots
    print("\nGenerating final field plots...")
    import numpy as np
    import torch
    from src.evaluation.visualization import plot_field_contours
    from pathlib import Path
    
    device = trainer.device
    trainer.model.eval()
    
    nx, ny = 100, 100
    x_min, x_max = cfg._data["problem"]["domain"]["x"]
    y_min, y_max = cfg._data["problem"]["domain"]["y"]
    t_end = cfg._data["problem"]["time"]["t_end"]
    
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
    
    fields = trainer.model(coords_tensor)
    
    arch = cfg._data["architecture"]["name"]
    problem_name = Path(args.config).stem
    results_dir = Path(cfg._data.get("output", {}).get("results_dir", "results")) / problem_name / arch
    results_dir.mkdir(parents=True, exist_ok=True)
    
    plot_field_contours(coords_tensor, fields, nx=nx, ny=ny, save_dir=results_dir, tag="final_fields")
    
    # Save raw data
    out_np = {k: v.detach().cpu().numpy().reshape(nx, ny) for k, v in fields.items() if isinstance(v, torch.Tensor)}
    np.savez(results_dir / "predicted_fields.npz", X=X, Y=Y, **out_np)
    print(f"Saved plots and data to {results_dir}")


if __name__ == "__main__":
    main()
