#!/usr/bin/env python
"""Generate publication-quality plots from APEX-PINN experiment results.

Usage
-----
    python scripts/plot_results.py --results_dir results/b4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.visualization import (
    plot_convergence_comparison,
    plot_pareto_front,
    plot_conservation_violation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot APEX-PINN Results")
    parser.add_argument(
        "--results_dir", type=str, required=True,
        help="Path to the directory containing experiment results.",
    )
    return parser.parse_args()


def load_histories(results_dir: Path) -> dict:
    """Load training_history.json for all architectures in the given dir."""
    histories = {}
    for arch_dir in results_dir.iterdir():
        if not arch_dir.is_dir():
            continue
        hist_file = arch_dir / "training_history.json"
        if hist_file.exists():
            with open(hist_file, "r") as f:
                histories[arch_dir.name] = json.load(f)
    return histories


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    
    if not results_dir.exists():
        print(f"Error: {results_dir} does not exist.")
        return

    plots_dir = results_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    
    print(f"Loading histories from {results_dir}...")
    histories = load_histories(results_dir)
    
    if not histories:
        print("No training histories found. Make sure experiments have completed.")
        return

    print("Generating Convergence Plots...")
    plot_convergence_comparison(
        histories, metric="total_loss", save_dir=plots_dir, tag="convergence_total"
    )
    plot_convergence_comparison(
        histories, metric="pde_ns", save_dir=plots_dir, tag="convergence_ns"
    )

    print("Generating Conservation Violation Plots...")
    # Format data for the conservation violation plotter
    cons_data = {}
    for arch, hist in histories.items():
        if "div_u" in hist[0] or "div_violation" in hist[0]:
            epochs = [h["epoch"] for h in hist]
            # Some versions might log div_u directly or grouped in a dict
            div_u = [h.get("div_u", h.get("div_violation", 0.0)) for h in hist]
            div_B = [h.get("div_B", 0.0) for h in hist]
            cons_data[arch] = {"epochs": epochs, "div_u": div_u, "div_B": div_B}
    
    if cons_data:
        plot_conservation_violation(cons_data, save_dir=plots_dir, tag="conservation")

    print(f"Plots saved to {plots_dir}")


if __name__ == "__main__":
    main()
