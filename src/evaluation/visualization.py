"""Publication-quality visualisation for APEX-PINN.

Generates all 10 planned paper figures with consistent styling:
contour plots, vector fields, convergence curves, Pareto fronts,
and uncertainty maps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import torch

# ---- Publication style ------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Colourblind-friendly palette for 3 architectures
ARCH_COLORS = {
    "mlp": "#0072B2",         # blue
    "kan": "#D55E00",         # vermilion
    "transformer": "#009E73", # teal
}
ARCH_LABELS = {
    "mlp": "MLP",
    "kan": "KAN",
    "transformer": "Transformer",
}


def _save(fig: plt.Figure, path: Path, name: str) -> Path:
    out = path / f"{name}.pdf"
    fig.savefig(out)
    fig.savefig(path / f"{name}.png")
    plt.close(fig)
    return out


# =====================================================================
# Contour / field plots
# =====================================================================

def plot_field_contours(
    coords: torch.Tensor,
    fields: Dict[str, torch.Tensor],
    nx: int = 64,
    ny: int = 64,
    save_dir: Optional[Path] = None,
    tag: str = "fields",
) -> plt.Figure:
    """Plot 2-D contour maps for multiple fields (u, v, T, Bx, By).

    Parameters
    ----------
    coords : (N, >=2)  — must be on a regular grid (nx*ny points).
    fields : dict of (N,) tensors.
    nx, ny : grid dimensions.
    save_dir : if provided, saves the figure.
    tag : filename prefix.
    """
    field_names = [k for k in ["u", "v", "T", "Bx", "By", "p"] if k in fields]
    n_fields = len(field_names)
    fig, axes = plt.subplots(1, n_fields, figsize=(4 * n_fields, 3.5))
    if n_fields == 1:
        axes = [axes]

    x = coords[:, 0].detach().cpu().numpy().reshape(nx, ny)
    y = coords[:, 1].detach().cpu().numpy().reshape(nx, ny)

    for ax, name in zip(axes, field_names):
        z = fields[name].detach().cpu().numpy().reshape(nx, ny)
        cf = ax.contourf(x, y, z, levels=50, cmap="RdBu_r")
        fig.colorbar(cf, ax=ax, shrink=0.8)
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

    fig.suptitle("Predicted Fields", fontweight="bold", y=1.02)
    fig.tight_layout()

    if save_dir:
        _save(fig, save_dir, tag)
    return fig


def plot_velocity_vectors(
    coords: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    nx: int = 32,
    ny: int = 32,
    save_dir: Optional[Path] = None,
    tag: str = "velocity_vectors",
) -> plt.Figure:
    """Quiver plot of the velocity field."""
    fig, ax = plt.subplots(figsize=(5, 5))

    x = coords[:, 0].detach().cpu().numpy().reshape(nx, ny)
    y = coords[:, 1].detach().cpu().numpy().reshape(nx, ny)
    uu = u.detach().cpu().numpy().reshape(nx, ny)
    vv = v.detach().cpu().numpy().reshape(nx, ny)
    speed = np.sqrt(uu**2 + vv**2)

    ax.contourf(x, y, speed, levels=30, cmap="viridis", alpha=0.6)
    ax.quiver(x[::2, ::2], y[::2, ::2], uu[::2, ::2], vv[::2, ::2],
              color="k", scale=None, width=0.003)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Velocity Field", fontweight="bold")
    ax.set_aspect("equal")
    fig.tight_layout()

    if save_dir:
        _save(fig, save_dir, tag)
    return fig


# =====================================================================
# Convergence curves  (Fig 5)
# =====================================================================

def plot_convergence_comparison(
    histories: Dict[str, List[Dict[str, float]]],
    metric: str = "total_loss",
    save_dir: Optional[Path] = None,
    tag: str = "convergence",
) -> plt.Figure:
    """Plot training loss curves for multiple architectures.

    Parameters
    ----------
    histories : dict mapping arch_name → list of epoch logs.
    metric : key to plot from the logs.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for arch, history in histories.items():
        epochs = [h["epoch"] for h in history if metric in h]
        values = [h[metric] for h in history if metric in h]
        ax.semilogy(
            epochs, values,
            label=ARCH_LABELS.get(arch, arch),
            color=ARCH_COLORS.get(arch, None),
            linewidth=1.5,
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.legend(frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3)
    ax.set_title("Training Convergence", fontweight="bold")
    fig.tight_layout()

    if save_dir:
        _save(fig, save_dir, tag)
    return fig


# =====================================================================
# Pareto front  (Fig 6)
# =====================================================================

def plot_pareto_front(
    results: Dict[str, Dict[str, float]],
    save_dir: Optional[Path] = None,
    tag: str = "pareto",
) -> plt.Figure:
    """Plot parameters vs accuracy Pareto front.

    Parameters
    ----------
    results : dict mapping arch_name → {"parameters", "l2_error"}.
    """
    fig, ax = plt.subplots(figsize=(6, 4.5))

    for arch, data in results.items():
        ax.scatter(
            data["parameters"] / 1000,  # in thousands
            data["l2_error"],
            s=120,
            color=ARCH_COLORS.get(arch, None),
            label=ARCH_LABELS.get(arch, arch),
            zorder=5,
            edgecolors="k",
            linewidth=0.5,
        )

    ax.set_xlabel("Parameters (thousands)")
    ax.set_ylabel("Relative L² Error")
    ax.set_yscale("log")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.3)
    ax.set_title("Accuracy vs Model Size", fontweight="bold")
    fig.tight_layout()

    if save_dir:
        _save(fig, save_dir, tag)
    return fig


# =====================================================================
# Conservation violation  (Fig 7)
# =====================================================================

def plot_conservation_violation(
    histories: Dict[str, Dict[str, List[float]]],
    save_dir: Optional[Path] = None,
    tag: str = "conservation",
) -> plt.Figure:
    """Plot ∇·u and ∇·B violation over training: hard vs soft.

    Parameters
    ----------
    histories : dict mapping label → {"epochs": [...], "div_u": [...], "div_B": [...]}.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    for label, data in histories.items():
        epochs = data["epochs"]
        style = "--" if "soft" in label.lower() else "-"

        if "div_u" in data:
            ax1.semilogy(epochs, data["div_u"], style, label=label, linewidth=1.5)
        if "div_B" in data:
            ax2.semilogy(epochs, data["div_B"], style, label=label, linewidth=1.5)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel(r"$\|\nabla \cdot \mathbf{u}\|$")
    ax1.set_title("Velocity Divergence", fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel(r"$\|\nabla \cdot \mathbf{B}\|$")
    ax2.set_title("Magnetic Divergence", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Hard vs Soft Constraint: Conservation Violation", fontweight="bold")
    fig.tight_layout()

    if save_dir:
        _save(fig, save_dir, tag)
    return fig


# =====================================================================
# Uncertainty map  (Fig 8)
# =====================================================================

def plot_uncertainty_map(
    coords: torch.Tensor,
    uncertainty: Dict[str, torch.Tensor],
    error: Optional[Dict[str, torch.Tensor]] = None,
    nx: int = 64,
    ny: int = 64,
    save_dir: Optional[Path] = None,
    tag: str = "uncertainty",
) -> plt.Figure:
    """Side-by-side uncertainty and error maps for validation.

    Parameters
    ----------
    coords : (N, >=2)
    uncertainty : dict mapping field_name → (N,) std values.
    error : dict mapping field_name → (N,) absolute error values.
    """
    fields = list(uncertainty.keys())
    n_cols = len(fields)
    n_rows = 2 if error else 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.5 * n_rows))
    if n_cols == 1:
        axes = np.array(axes).reshape(n_rows, 1)
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    x = coords[:, 0].detach().cpu().numpy().reshape(nx, ny)
    y = coords[:, 1].detach().cpu().numpy().reshape(nx, ny)

    for j, field in enumerate(fields):
        # Uncertainty
        z = uncertainty[field].detach().cpu().numpy().reshape(nx, ny)
        cf = axes[0, j].contourf(x, y, z, levels=30, cmap="hot_r")
        fig.colorbar(cf, ax=axes[0, j], shrink=0.8)
        axes[0, j].set_title(f"{field} — Uncertainty (σ)", fontweight="bold")
        axes[0, j].set_aspect("equal")

        # Error (if provided)
        if error and field in error:
            z_err = error[field].detach().cpu().numpy().reshape(nx, ny)
            cf2 = axes[1, j].contourf(x, y, z_err, levels=30, cmap="hot_r")
            fig.colorbar(cf2, ax=axes[1, j], shrink=0.8)
            axes[1, j].set_title(f"{field} — |Error|", fontweight="bold")
            axes[1, j].set_aspect("equal")

    fig.suptitle(
        "Multi-Architecture Uncertainty vs Actual Error", fontweight="bold", y=1.02
    )
    fig.tight_layout()

    if save_dir:
        _save(fig, save_dir, tag)
    return fig
