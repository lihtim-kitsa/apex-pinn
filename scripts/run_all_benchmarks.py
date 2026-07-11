#!/usr/bin/env python
"""Run the full APEX-PINN experimental suite.

Executes all 5 benchmarks × 3 architectures = 15 experiments.

Usage
-----
    python scripts/run_all_benchmarks.py
    python scripts/run_all_benchmarks.py --benchmarks b1 b3 --archs mlp kan
"""

from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path

# Fix for OpenMP duplicate lib issue on Windows/Anaconda
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import Config
from src.training.trainer import APEXTrainer
from src.utils.logger import setup_logger


BENCHMARK_CONFIGS = {
    "b1": "configs/benchmark_b1.yaml",
    "b2": "configs/benchmark_b2.yaml",
    "b3": "configs/benchmark_b3.yaml",
    "b4": "configs/benchmark_b4.yaml",
    "b5": "configs/benchmark_b5.yaml",
    "b6": "configs/benchmark_b6.yaml",
    "b7": "configs/benchmark_b7.yaml",
    "b8": "configs/benchmark_b8.yaml",
    "b9": "configs/benchmark_b9.yaml",
    "b10": "configs/benchmark_b10.yaml",
}

ARCHITECTURES = ["mlp", "kan", "transformer"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all APEX-PINN benchmarks")
    parser.add_argument(
        "--benchmarks", nargs="+", default=list(BENCHMARK_CONFIGS.keys()),
        help="Which benchmarks to run (default: all).",
    )
    parser.add_argument(
        "--archs", nargs="+", default=ARCHITECTURES,
        help="Which architectures to test (default: all).",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[42],
        help="Random seeds for robustness evaluation.",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override number of training epochs for all runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logger()

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    all_results = {}

    total = len(args.benchmarks) * len(args.archs) * len(args.seeds)
    run_idx = 0

    for benchmark in args.benchmarks:
        config_path = BENCHMARK_CONFIGS[benchmark]
        for arch in args.archs:
            for seed in args.seeds:
                run_idx += 1
                run_name = f"{benchmark}_{arch}_seed{seed}"
                logger.info(
                    f"\n{'='*60}\n"
                    f"Run {run_idx}/{total}: {run_name}\n"
                    f"{'='*60}"
                )

                cfg = Config(config_path)
                cfg._data["architecture"]["name"] = arch
                cfg._data["training"]["seed"] = seed
                if args.epochs is not None:
                    cfg._data["training"]["epochs"] = args.epochs
                cfg._data["output"]["results_dir"] = str(
                    results_dir / benchmark
                )

                try:
                    trainer = APEXTrainer(cfg)
                    summary = trainer.train()
                    all_results[run_name] = summary
                    logger.info(f"✓ {run_name} completed successfully.")
                except Exception as e:
                    logger.error(f"✗ {run_name} FAILED: {e}")
                    all_results[run_name] = {"error": str(e)}

    # Save consolidated results
    out_path = results_dir / "all_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"\nAll results saved to {out_path}")


if __name__ == "__main__":
    main()
