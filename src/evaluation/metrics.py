"""Evaluation metrics for APEX-PINN benchmarks.

Provides all metrics listed in the paper's experimental design:
    * Relative L² error
    * Pointwise max error
    * Conservation-law violation (∇·u, ∇·B)
    * Energy balance error
    * Timing (training / inference)
    * Robustness (variance across seeds)
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn


# =====================================================================
# Accuracy metrics
# =====================================================================

def relative_l2_error(
    pred: torch.Tensor,
    ref: torch.Tensor,
) -> float:
    """Relative L² error: ‖pred − ref‖₂ / ‖ref‖₂.

    Parameters
    ----------
    pred, ref : (N,) or (N, D) tensors.
    """
    diff_norm = torch.norm(pred - ref).item()
    ref_norm = torch.norm(ref).item()
    return diff_norm / (ref_norm + 1e-10)


def max_pointwise_error(
    pred: torch.Tensor,
    ref: torch.Tensor,
) -> float:
    """Maximum absolute pointwise error."""
    return torch.max(torch.abs(pred - ref)).item()


def mean_squared_error(
    pred: torch.Tensor,
    ref: torch.Tensor,
) -> float:
    """Mean squared error."""
    return torch.mean((pred - ref) ** 2).item()


# =====================================================================
# Physics-fidelity metrics
# =====================================================================

def divergence_violation(
    u: torch.Tensor,
    v: torch.Tensor,
    coords: torch.Tensor,
) -> Dict[str, float]:
    """Compute statistics of ∇·(u, v) = ∂u/∂x + ∂v/∂y.

    Parameters
    ----------
    u, v : (N,)
        Velocity components.
    coords : (N, >=2)
        Spatial coordinates with ``requires_grad``.

    Returns
    -------
    dict with ``"mean_abs"``, ``"max_abs"``, ``"rms"`` keys.
    """
    def _grad_component(field, coords, idx):
        if field.dim() == 1:
            field = field.unsqueeze(-1)
        g = torch.autograd.grad(
            field, coords,
            grad_outputs=torch.ones_like(field),
            create_graph=False,
            retain_graph=True,
        )[0]
        return g[:, idx]

    u_x = _grad_component(u, coords, 0)
    v_y = _grad_component(v, coords, 1)
    div = u_x + v_y

    return {
        "mean_abs": torch.mean(torch.abs(div)).item(),
        "max_abs": torch.max(torch.abs(div)).item(),
        "rms": torch.sqrt(torch.mean(div ** 2)).item(),
    }


def energy_balance_error(
    fields: Dict[str, torch.Tensor],
    coords: torch.Tensor,
    Re: float = 100.0,
    Pr: float = 0.71,
) -> float:
    """Estimate global energy-balance violation.

    Computes the integral of the energy-equation residual over the
    domain as a proxy for conservation error.  In a perfectly
    conservative scheme this would be zero.

    Returns
    -------
    float
        RMS of the energy residual.
    """
    from src.physics.heat_transfer import heat_transfer_residual

    res = heat_transfer_residual(fields, coords, Re=Re, Pr=Pr)
    return torch.sqrt(torch.mean(res["energy"] ** 2)).item()


# =====================================================================
# Timing metrics
# =====================================================================

def measure_inference_time(
    model: nn.Module,
    sample_coords: torch.Tensor,
    n_runs: int = 100,
) -> Dict[str, float]:
    """Measure average inference latency.

    Returns
    -------
    dict with ``"mean_ms"``, ``"std_ms"`` keys.
    """
    model.eval()
    times = []
    with torch.no_grad():
        # Warm-up
        for _ in range(10):
            _ = model(sample_coords)

        for _ in range(n_runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(sample_coords)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)  # ms

    times_t = torch.tensor(times)
    return {
        "mean_ms": times_t.mean().item(),
        "std_ms": times_t.std().item(),
    }


# =====================================================================
# Comprehensive evaluation
# =====================================================================

def evaluate_model(
    model: nn.Module,
    ref_coords: torch.Tensor,
    ref_fields: Dict[str, torch.Tensor],
    phys_params: Dict[str, float],
) -> Dict[str, Any]:
    """Run full evaluation suite on a trained model.

    Parameters
    ----------
    model : CoupledMHDSystem
        Trained APEX-PINN model.
    ref_coords : (M, input_dim)
        Reference solution coordinates.
    ref_fields : dict
        Reference field values at those coordinates.
    phys_params : dict
        Physics parameters ``{Re, Ha, Ra, Pr, Rem}``.

    Returns
    -------
    dict
        Comprehensive metrics dictionary.
    """
    model.eval()
    coords = ref_coords.requires_grad_(True)
    pred_fields = model(coords)

    metrics: Dict[str, Any] = {}

    # Per-field accuracy
    for key in ["u", "v", "T", "Bx", "By"]:
        if key in pred_fields and key in ref_fields:
            metrics[f"{key}_l2_rel"] = relative_l2_error(
                pred_fields[key], ref_fields[key]
            )
            metrics[f"{key}_max_err"] = max_pointwise_error(
                pred_fields[key], ref_fields[key]
            )

    # Divergence violation
    metrics["div_u"] = divergence_violation(
        pred_fields["u"], pred_fields["v"], coords
    )
    if "Bx" in pred_fields and "By" in pred_fields:
        metrics["div_B"] = divergence_violation(
            pred_fields["Bx"], pred_fields["By"], coords
        )

    # Energy balance
    metrics["energy_balance"] = energy_balance_error(
        pred_fields, coords,
        Re=phys_params.get("Re", 100.0),
        Pr=phys_params.get("Pr", 0.71),
    )

    # Inference timing
    with torch.no_grad():
        metrics["inference"] = measure_inference_time(model, coords)

    return metrics
