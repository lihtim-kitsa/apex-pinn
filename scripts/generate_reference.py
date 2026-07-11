#!/usr/bin/env python
"""Generate reference solutions for APEX-PINN benchmarks.

This script uses the analytical and semi-analytical solutions in
`src.evaluation.reference_solutions` to produce dense reference grids
that can be used for multi-fidelity training or final validation.

Usage
-----
    python scripts/generate_reference.py --benchmark b1
    python scripts/generate_reference.py --benchmark b3 --nx 128 --ny 128
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.reference_solutions import (
    generate_reference_grid,
    ghia_benchmark,
    hartmann_flow,
    manufactured_solution,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Reference Solutions")
    parser.add_argument(
        "--benchmark", type=str, required=True,
        choices=["b1", "b3", "manufactured"],
        help="Which reference solution to generate.",
    )
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--ny", type=int, default=64)
    parser.add_argument("--nt", type=int, default=10)
    parser.add_argument(
        "--out_dir", type=str, default="data/reference",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating reference data for {args.benchmark}...")

    if args.benchmark == "b1":
        # Ghia benchmark data (only 1D centrelines available, no dense grid)
        data = ghia_benchmark(Re=100.0)
        out_path = out_dir / "ghia_re100.pt"
        torch.save(data, out_path)
        print(f"Saved 1D centreline benchmark data to {out_path}")

    elif args.benchmark == "b3":
        # Hartmann flow (analytical)
        grid = generate_reference_grid(args.nx, args.ny, args.nt)
        # Extract y coordinate for 1D analytical profile
        y = grid[:, 1]
        fields = hartmann_flow(y, Ha=10.0, U_wall=1.0, B0=1.0)
        
        data = {
            "coords": grid,
            "fields": fields,
        }
        out_path = out_dir / f"hartmann_nx{args.nx}_ny{args.ny}.pt"
        torch.save(data, out_path)
        print(f"Saved 2D Hartmann flow reference to {out_path}")

    elif args.benchmark == "manufactured":
        # Manufactured solution
        grid = generate_reference_grid(args.nx, args.ny, args.nt)
        fields = manufactured_solution(grid)
        
        data = {
            "coords": grid,
            "fields": fields,
        }
        out_path = out_dir / f"manufactured_nx{args.nx}_ny{args.ny}.pt"
        torch.save(data, out_path)
        print(f"Saved 2D manufactured solution reference to {out_path}")


if __name__ == "__main__":
    main()
