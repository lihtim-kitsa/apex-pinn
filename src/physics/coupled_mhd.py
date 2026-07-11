"""Fully coupled MHD system for APEX-PINN.

This module wires together:
    * Navier–Stokes (with Lorentz force + buoyancy)
    * Heat transfer (with Joule heating)
    * Electromagnetic induction (with advection + stretching)
    * Hard-constraint layer (div-free velocity + div-free B)

It serves as the single entry-point used by the trainer.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.architectures.base import PINNBackbone
from src.physics.hard_constraints import HardConstraintLayer
from src.physics.navier_stokes import navier_stokes_residuals
from src.physics.heat_transfer import heat_transfer_residual
from src.physics.electromagnetics import electromagnetics_residuals


class CoupledMHDSystem(nn.Module):
    """Complete physics-informed forward model.

    Wraps a backbone, hard-constraint layer, and all PDE residual
    computations into one ``nn.Module`` so the trainer only needs to
    call ``model.residuals(coords, params)``.

    Parameters
    ----------
    backbone : PINNBackbone
        Any APEX-PINN backbone (MLP, KAN, Transformer).
    hard_constraints : dict, optional
        ``{"div_free_velocity": bool, "div_free_B": bool, ...}``.
    domain : dict, optional
        ``{"x": [x0, x1], "y": [y0, y1]}``.
    """

    def __init__(
        self,
        backbone: PINNBackbone,
        hard_constraints: Optional[Dict[str, bool]] = None,
        domain: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone

        hc = hard_constraints or {}
        self.constraint_layer = HardConstraintLayer(
            div_free_velocity=hc.get("div_free_velocity", True),
            div_free_B=hc.get("div_free_B", True),
            enforce_bc=hc.get("enforce_bc", False),
            domain=domain or {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        )

    def forward(
        self,
        coords: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Predict physical fields at the given coordinates.

        Parameters
        ----------
        coords : (N, input_dim)
            Must have ``requires_grad=True`` for PDE residual computation.

        Returns
        -------
        dict
            Named physical fields: ``u, v, p, T, Bx, By, psi, A``.
        """
        raw = self.backbone(coords)
        fields = self.constraint_layer(raw, coords)
        return fields

    def residuals(
        self,
        coords: torch.Tensor,
        Re: float = 100.0,
        Ha: float = 10.0,
        Ra: float = 1e4,
        Pr: float = 0.71,
        Rem: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """Compute all PDE residuals for the coupled system.

        Parameters
        ----------
        coords : (N, input_dim)
            Collocation points with ``requires_grad=True``.
        Re, Ha, Ra, Pr, Rem : float
            Non-dimensional physics parameters.

        Returns
        -------
        dict
            All residual components:
            ``momentum_x, momentum_y, continuity,
              energy, induction_x, induction_y, div_B``.
        """
        fields = self.forward(coords)

        # Navier-Stokes
        ns_res = navier_stokes_residuals(
            fields, coords, Re=Re, Ha=Ha, Ra=Ra, Pr=Pr,
        )

        # Heat transfer
        ht_res = heat_transfer_residual(
            fields, coords, Re=Re, Pr=Pr, Ha=Ha,
        )

        # Electromagnetics
        em_res = electromagnetics_residuals(
            fields, coords, Rem=Rem,
        )

        # Merge all residuals
        all_residuals = {}
        all_residuals.update(ns_res)
        all_residuals.update(ht_res)
        all_residuals.update(em_res)
        return all_residuals

    def compute_total_pde_loss(
        self,
        coords: torch.Tensor,
        Re: float = 100.0,
        Ha: float = 10.0,
        Ra: float = 1e4,
        Pr: float = 0.71,
        Rem: float = 1.0,
        weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute weighted MSE losses for every PDE residual.

        Parameters
        ----------
        coords : (N, input_dim)
        Re, Ha, Ra, Pr, Rem : float
        weights : dict, optional
            Per-residual weight multipliers.

        Returns
        -------
        dict
            Per-residual MSE losses plus ``"total"`` key.
        """
        residuals = self.residuals(coords, Re, Ha, Ra, Pr, Rem)
        weights = weights or {}

        losses: Dict[str, torch.Tensor] = {}
        total = torch.tensor(0.0, device=coords.device)

        for name, res in residuals.items():
            mse = torch.mean(res ** 2)
            w = weights.get(name, 1.0)
            losses[name] = mse
            total = total + w * mse

        losses["total"] = total
        return losses
