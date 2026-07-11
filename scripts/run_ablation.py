#!/usr/bin/env python
"""Run ablation studies for the APEX-PINN paper.

Ablation matrix (per benchmark):
    1. Hard constraints ON vs OFF   × 3 architectures
    2. Adaptive collocation ON vs OFF   × 3 architectures
    3. Multi-fidelity ON vs OFF     × 3 architectures
    4. Architecture scaling (50K, 100K, 200K, 500K params) — MLP only

Usage
-----
    python scripts/run_ablation.py --benchmark b4
    python scripts/run_ablation.py --benchmark b1 --ablation hard_constraints
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import Config
from src.training.trainer import APEXTrainer
from src.utils.logger import setup_logger


BENCHMARK_CONFIGS = {
    "b1": "configs/benchmark_b1.yaml",
    "b3": "configs/benchmark_b3.yaml",
    "b4": "configs/benchmark_b4.yaml",
}

ARCHITECTURES = ["mlp", "kan", "transformer"]

# Scaling configs: approximate parameter counts
MLP_SCALING = {
    "50K": [128, 128, 128, 128],
    "100K": [192, 192, 192, 192],
    "200K": [256, 256, 256, 256, 256],
    "500K": [384, 384, 384, 384, 384, 384],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="APEX-PINN Ablation Studies")
    parser.add_argument(
        "--benchmark", type=str, default="b4",
        choices=list(BENCHMARK_CONFIGS.keys()),
    )
    parser.add_argument(
        "--ablation", type=str, default="all",
        choices=["hard_constraints", "adaptive", "multi_fidelity", "scaling", "all"],
    )
    parser.add_argument("--epochs", type=int, default=5000)
    return parser.parse_args()


def run_single(cfg: Config, name: str, results: dict) -> None:
    logger = setup_logger()
    try:
        trainer = APEXTrainer(cfg)
        summary = trainer.train()
        results[name] = summary
        logger.info(f"✓ {name} done.")
    except Exception as e:
        logger.error(f"✗ {name} FAILED: {e}")
        results[name] = {"error": str(e)}


def main() -> None:
    args = parse_args()
    config_path = BENCHMARK_CONFIGS[args.benchmark]
    results_dir = Path("results") / "ablations" / args.benchmark
    results_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    ablations = (
        ["hard_constraints", "adaptive", "multi_fidelity", "scaling"]
        if args.ablation == "all"
        else [args.ablation]
    )

    for ablation in ablations:
        if ablation == "hard_constraints":
            for arch in ARCHITECTURES:
                for hc_on in [True, False]:
                    tag = f"hc_{'on' if hc_on else 'off'}"
                    name = f"{ablation}_{arch}_{tag}"
                    cfg = Config(config_path)
                    cfg._data["architecture"]["name"] = arch
                    cfg._data["training"]["epochs"] = args.epochs
                    cfg._data["hard_constraints"]["div_free_velocity"] = hc_on
                    cfg._data["hard_constraints"]["div_free_B"] = hc_on
                    cfg._data["output"]["results_dir"] = str(results_dir)
                    run_single(cfg, name, results)

        elif ablation == "adaptive":
            for arch in ARCHITECTURES:
                for rac_on in [True, False]:
                    tag = f"rac_{'on' if rac_on else 'off'}"
                    name = f"{ablation}_{arch}_{tag}"
                    cfg = Config(config_path)
                    cfg._data["architecture"]["name"] = arch
                    cfg._data["training"]["epochs"] = args.epochs
                    cfg._data["collocation"]["adaptive"]["enabled"] = rac_on
                    cfg._data["output"]["results_dir"] = str(results_dir)
                    run_single(cfg, name, results)

        elif ablation == "multi_fidelity":
            for arch in ARCHITECTURES:
                for mf_on in [True, False]:
                    tag = f"mf_{'on' if mf_on else 'off'}"
                    name = f"{ablation}_{arch}_{tag}"
                    cfg = Config(config_path)
                    cfg._data["architecture"]["name"] = arch
                    cfg._data["training"]["epochs"] = args.epochs
                    cfg._data["multi_fidelity"]["enabled"] = mf_on
                    cfg._data["output"]["results_dir"] = str(results_dir)
                    run_single(cfg, name, results)

        elif ablation == "scaling":
            for label, dims in MLP_SCALING.items():
                name = f"scaling_mlp_{label}"
                cfg = Config(config_path)
                cfg._data["architecture"]["name"] = "mlp"
                cfg._data["architecture"]["mlp"]["hidden_dims"] = dims
                cfg._data["training"]["epochs"] = args.epochs
                cfg._data["output"]["results_dir"] = str(results_dir)
                run_single(cfg, name, results)

    # Save
    out_path = results_dir / "ablation_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nAblation results saved to {out_path}")


if __name__ == "__main__":
    main()
