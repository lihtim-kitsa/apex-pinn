# APEX-PINN: Adaptive Physics-EXact Neural Networks

> **A Unified Framework for Residual-Adaptive, Physics-Exact Neural PDE Solvers with Multi-Architecture Benchmarking Across Coupled Fluid-Thermal-Electromagnetic Systems**

## What is APEX-PINN?

Physics-Informed Neural Networks (PINNs) have emerged as powerful tools for solving complex Partial Differential Equations (PDEs) by embedding physical laws directly into the neural network's loss function. However, standard PINNs often struggle with complex, highly-coupled multiphysics systems, suffer from optimization challenges, and typically rely solely on standard Multi-Layer Perceptrons (MLPs) without exploring modern architectures.

**APEX-PINN** is a comprehensive research framework designed to overcome these limitations. It provides a robust, unified platform for solving tightly coupled fluid-thermal-electromagnetic PDE systems. The framework systematically benchmarks three fundamentally different neural network architectures to evaluate their performance, accuracy, and efficiency in solving physical systems:
- **MLPs (Multi-Layer Perceptrons):** The traditional standard for PINNs.
- **KANs (Kolmogorov-Arnold Networks):** A novel architecture placing learnable activation functions on edges, offering potential benefits in parameter efficiency and interpretability for physical systems.
- **Transformers:** Leveraging attention mechanisms to capture long-range spatial and temporal dependencies in complex physical fields.

## Core Innovations

APEX-PINN introduces several novel contributions to the field of scientific machine learning:

1. **Hard Conservation-Law Enforcement ("Physics-Exact"):** Unlike standard PINNs that weakly enforce physical laws via soft loss penalties, APEX-PINN utilizes exact mathematical constructions (like stream functions and magnetic vector potentials) to guarantee that critical conservation laws—specifically divergence-free velocity and magnetic fields—are strictly satisfied by construction, down to machine precision.
2. **Residual-Adaptive Collocation:** The framework intelligently and dynamically distributes its training points (collocation points) during the optimization process. It automatically concentrates points in regions where the PDE residual (error) is highest (e.g., boundary layers, vortex cores, and sharp thermal gradients), significantly accelerating convergence and improving accuracy.
3. **Multi-Fidelity Staged Training:** To help the network navigate complex loss landscapes, APEX-PINN employs a curriculum learning approach. It transitions from training on simplified analytical approximations or sparse finite element (FEM) data, to eventually solving the pure, unassisted physics equations.
4. **Multi-Architecture Uncertainty Quantification (UQ):** By training different architectures (MLP, KAN, Transformer) on the same problem, APEX-PINN uses the variance or "disagreement" between their predictions as a proxy for epistemic uncertainty, identifying regions where the physical solution is least reliable.
5. **Inverse Problem Solving:** Beyond forward simulations, the framework can act as an inverse solver, successfully recovering unknown physical parameters (like the Reynolds or Hartmann numbers) from sparse, noisy observational data.

## The Physical System: Magnetohydrodynamics & Heat Transfer

The flagship benchmark of APEX-PINN is an **inductively heated cavity flow**—a highly non-linear, coupled system governed by three interacting physical domains:

- **Fluid Dynamics (Navier-Stokes Equations):** Simulates the flow of a fluid. The fluid motion is heavily influenced by external forces: **Lorentz forces** (from the magnetic field acting on the conductive fluid) and **buoyancy forces** (from temperature differences).
- **Heat Transfer (Energy Equation):** Models the temperature distribution. The heat is advected by the fluid flow and is also generated internally via **Joule heating** (ohmic heating caused by induced electrical currents).
- **Electromagnetics (Magnetic Induction Equation):** Tracks the evolution of the magnetic field as it interacts with the moving conductive fluid, describing how the fluid stretches and advects magnetic field lines, and how the magnetic field diffuses.

This 3-way coupling (Thermal → Fluid, EM → Fluid, EM → Thermal) provides a rigorous testbed for the neural architectures.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run a single benchmark
python scripts/run_benchmark.py --config configs/benchmark_b1.yaml --arch mlp

# Run all benchmarks
python scripts/run_all_benchmarks.py

# Run ablation studies
python scripts/run_ablation.py --benchmark b4

# Run tests
python -m pytest tests/ -v
```

## Project Structure

```
PINNs/
├── configs/              # YAML experiment configurations
├── src/
│   ├── architectures/    # MLP, KAN, Transformer backbones
│   ├── physics/          # PDE residuals & hard constraints
│   ├── training/         # Trainer, loss, adaptive sampling
│   ├── evaluation/       # Metrics, visualisation, UQ
│   └── inverse/          # Inverse problem solver
├── scripts/              # Experiment runners
├── tests/                # Unit tests
└── results/              # Auto-generated outputs
```

## Benchmarks

| # | Problem | Coupling | Validation |
|:--|:--------|:---------|:-----------|
| B1 | Lid-Driven Cavity | Fluid only | Ghia et al. (1982) |
| B2 | Natural Convection | Thermal → Fluid | Literature |
| B3 | Hartmann Flow | EM → Fluid | Exact analytical |
| B4 | Coupled MHD Cavity | Full 3-way | FEM reference |
| B5 | Inverse Problem | All | Parameter recovery |
| B6 | Taylor-Green Vortex | Fluid only | Energy dissipation |
| B7 | Rayleigh-Bénard Convection | Thermal → Fluid | Instability tests |
| B8 | Kovasznay Flow | Fluid only | Exact analytical |
| B9 | Flow Past a Cylinder | Fluid only | Drag/lift & wake |
| B10 | Orszag-Tang Vortex | Full 3-way | MHD turbulence |

## Citation

If you use APEX-PINN in your research, please cite:

```bibtex
@article{apex-pinn-2026,
  title={APEX-PINN: A Unified Framework for Residual-Adaptive, Physics-Exact
         Neural PDE Solvers with Multi-Architecture Benchmarking},
  year={2026}
}
```
