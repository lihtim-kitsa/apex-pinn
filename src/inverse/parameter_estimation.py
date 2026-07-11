"""Inverse problem solver for APEX-PINN (Benchmark B5).

Jointly learns the PDE solution AND unknown physics parameters
(e.g. Hartmann number Ha, Rayleigh number Ra) from sparse
observational data.

Architecture
------------
The physics parameters are wrapped as ``nn.Parameter`` and optimised
alongside the network weights.  The PDE residuals use the *current*
parameter estimates, creating a feedback loop:

    sparse data  →  constrain solution fields
    PDE residuals  →  constrain parameter values (via sensitivity)

This is fundamentally an inverse problem and constitutes a key
contribution of APEX-PINN for practical applications where material
properties or operating conditions are unknown.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import trange

from src.architectures.base import PINNBackbone
from src.physics.coupled_mhd import CoupledMHDSystem
from src.utils.logger import get_logger


class InverseParameterEstimator(nn.Module):
    """Wrap a CoupledMHDSystem with learnable physics parameters.

    Parameters
    ----------
    model : CoupledMHDSystem
        The forward model (backbone + hard constraints).
    unknown_params : dict
        Initial guesses for unknown parameters.
        E.g. ``{"Ha": 5.0, "Ra": 1e3}`` when the true values are
        ``Ha=10, Ra=1e4``.
    known_params : dict
        Fixed (known) parameters.
        E.g. ``{"Re": 100.0, "Pr": 0.71, "Rem": 1.0}``.
    """

    def __init__(
        self,
        model: CoupledMHDSystem,
        unknown_params: Dict[str, float],
        known_params: Dict[str, float],
    ) -> None:
        super().__init__()
        self.model = model
        self.known_params = known_params

        # Wrap unknowns as learnable nn.Parameters (in log-space for
        # positivity, since Ha, Ra are always > 0)
        self.log_params = nn.ParameterDict()
        for name, init_val in unknown_params.items():
            self.log_params[name] = nn.Parameter(
                torch.log(torch.tensor(max(init_val, 1e-6)))
            )

    def get_physics_params(self) -> Dict[str, float]:
        """Return current parameter estimates (in physical space)."""
        params = dict(self.known_params)
        for name, log_val in self.log_params.items():
            params[name] = torch.exp(log_val).item()
        return params

    def get_physics_params_tensor(self) -> Dict[str, torch.Tensor]:
        """Return current parameter estimates as differentiable tensors."""
        params = {k: torch.tensor(v) for k, v in self.known_params.items()}
        for name, log_val in self.log_params.items():
            params[name] = torch.exp(log_val)
        return params

    def forward(
        self, coords: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Predict fields at given coordinates."""
        return self.model(coords)

    def compute_inverse_loss(
        self,
        coords_interior: torch.Tensor,
        data_coords: torch.Tensor,
        data_values: Dict[str, torch.Tensor],
        pde_weight: float = 1.0,
        data_weight: float = 10.0,
    ) -> Dict[str, torch.Tensor]:
        """Compute combined PDE + data loss for inverse problem.

        Parameters
        ----------
        coords_interior : (N, input_dim)
            Collocation points for PDE residuals.
        data_coords : (M, input_dim)
            Sparse observation locations.
        data_values : dict
            Observed field values at data_coords.
        pde_weight, data_weight : float
            Relative importance.

        Returns
        -------
        dict with ``"pde_loss"``, ``"data_loss"``, ``"total"`` keys.
        """
        # Current parameter estimates
        params = self.get_physics_params()

        # PDE loss
        pde_losses = self.model.compute_total_pde_loss(
            coords_interior, **params
        )
        pde_loss = pde_losses["total"]

        # Data loss
        predictions = self.model(data_coords)
        data_loss = torch.tensor(0.0, device=data_coords.device)
        n_fields = 0
        for key, ref in data_values.items():
            if key in predictions:
                data_loss = data_loss + torch.mean(
                    (predictions[key] - ref) ** 2
                )
                n_fields += 1
        if n_fields > 0:
            data_loss = data_loss / n_fields

        total = pde_weight * pde_loss + data_weight * data_loss

        return {
            "pde_loss": pde_loss,
            "data_loss": data_loss,
            "total": total,
        }


def run_inverse_problem(
    model: CoupledMHDSystem,
    unknown_params: Dict[str, float],
    known_params: Dict[str, float],
    data_coords: torch.Tensor,
    data_values: Dict[str, torch.Tensor],
    collocation_coords: torch.Tensor,
    epochs: int = 5000,
    lr: float = 1e-3,
    pde_weight: float = 1.0,
    data_weight: float = 10.0,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Run a full inverse-problem experiment.

    Parameters
    ----------
    model : CoupledMHDSystem
        Pre-trained or fresh model.
    unknown_params : dict
        Initial guesses for unknown parameters.
    known_params : dict
        Known physics parameters.
    data_coords : (M, 3)
        Sparse observation locations ``(x, y, t)``.
    data_values : dict
        Observed field values.
    collocation_coords : (N, 3)
        Interior collocation points.
    epochs, lr : training hyperparameters.
    pde_weight, data_weight : loss weights.
    device : target device.

    Returns
    -------
    dict with ``"estimated_params"``, ``"history"``, ``"final_losses"``.
    """
    logger = get_logger()

    estimator = InverseParameterEstimator(
        model, unknown_params, known_params
    ).to(device)

    optimizer = optim.Adam(estimator.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )

    # Append parameter columns to coordinates
    def _append_params(coords: torch.Tensor) -> torch.Tensor:
        N = coords.shape[0]
        params = estimator.get_physics_params()
        extras = []
        for key in ["Ha", "Ra", "Rem"]:
            val = params.get(key, known_params.get(key, 1.0))
            extras.append(torch.full((N, 1), val, device=device))
        full = torch.cat([coords] + extras, dim=1)
        return full.requires_grad_(True)

    history: List[Dict[str, Any]] = []

    pbar = trange(epochs, desc="Inverse problem")
    for epoch in pbar:
        optimizer.zero_grad()

        # Build full coordinate tensors
        int_coords = _append_params(collocation_coords.to(device))
        dat_coords = _append_params(data_coords.to(device))

        losses = estimator.compute_inverse_loss(
            int_coords, dat_coords, data_values,
            pde_weight=pde_weight,
            data_weight=data_weight,
        )

        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(estimator.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        # Log progress
        current_params = estimator.get_physics_params()
        entry = {
            "epoch": epoch,
            "total_loss": losses["total"].item(),
            "pde_loss": losses["pde_loss"].item(),
            "data_loss": losses["data_loss"].item(),
            **{f"est_{k}": v for k, v in current_params.items()
               if k in unknown_params},
        }
        history.append(entry)

        if (epoch + 1) % 500 == 0:
            param_str = ", ".join(
                f"{k}={v:.4f}" for k, v in current_params.items()
                if k in unknown_params
            )
            logger.info(
                f"Inverse epoch {epoch + 1}: loss={losses['total'].item():.4e}, "
                f"params=[{param_str}]"
            )
            pbar.set_postfix(
                loss=f"{losses['total'].item():.3e}",
                **{k: f"{v:.2f}" for k, v in current_params.items()
                   if k in unknown_params},
            )

    final_params = estimator.get_physics_params()
    logger.info(f"Inverse problem complete. Estimated: {final_params}")

    return {
        "estimated_params": {
            k: v for k, v in final_params.items() if k in unknown_params
        },
        "history": history,
        "final_losses": {
            k: v.item() for k, v in losses.items()
        },
    }
