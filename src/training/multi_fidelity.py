"""Multi-fidelity staged training pipeline for APEX-PINN.

Three-stage training:
    Stage 1 — Analytical warm-start:  Train against coarse analytical
              approximations (e.g. Oseen linearisation, Stokes solution).
    Stage 2 — Sparse data fine-tuning: Incorporate sparse high-fidelity
              reference data (FEM / spectral) alongside physics losses.
    Stage 3 — Pure physics-informed:  Remove data supervision entirely
              and rely solely on PDE residuals for extrapolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class FidelityStage:
    """Configuration for a single training stage."""
    name: str
    epochs: int
    data_weight: float = 1.0
    n_data_points: int = 0
    # Reference data tensors (populated at runtime)
    data_coords: Optional[torch.Tensor] = field(default=None, repr=False)
    data_values: Optional[torch.Tensor] = field(default=None, repr=False)


class MultiFidelityScheduler:
    """Manage staged training with varying data supervision.

    Parameters
    ----------
    stages : list of dict
        Stage definitions from the config, e.g.
        ``[{"name": "analytical", "epochs": 2000, "data_weight": 1.0}, ...]``
    total_epochs : int
        Total training budget.
    """

    def __init__(
        self,
        stages: List[Dict],
        total_epochs: int = 10000,
    ) -> None:
        self.stages: List[FidelityStage] = []
        cumulative = 0
        for s in stages:
            self.stages.append(
                FidelityStage(
                    name=s["name"],
                    epochs=s["epochs"],
                    data_weight=s.get("data_weight", 1.0),
                    n_data_points=s.get("n_data", 0),
                )
            )
            cumulative += s["epochs"]

        # If stages don't cover the full budget, extend the last stage
        if cumulative < total_epochs and self.stages:
            self.stages[-1].epochs += total_epochs - cumulative

        self.total_epochs = total_epochs

    def get_active_stage(self, epoch: int) -> FidelityStage:
        """Return the stage active at the given epoch."""
        cumulative = 0
        for stage in self.stages:
            cumulative += stage.epochs
            if epoch < cumulative:
                return stage
        return self.stages[-1]

    def load_reference_data(
        self,
        stage_name: str,
        coords: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Attach reference data to a named stage.

        Parameters
        ----------
        stage_name : str
            Must match a stage's ``name`` field.
        coords : (M, 3)
            Reference data coordinates ``(x, y, t)``.
        values : (M, K)
            Reference field values at those coordinates.
        """
        for stage in self.stages:
            if stage.name == stage_name:
                stage.data_coords = coords
                stage.data_values = values
                return
        raise ValueError(f"No stage named '{stage_name}'")

    def data_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        epoch: int,
        coords: torch.Tensor,
    ) -> torch.Tensor:
        """Compute data-fidelity loss for the current stage.

        Parameters
        ----------
        predictions : dict
            Model predictions at reference-data coordinates.
        epoch : int
            Current epoch.
        coords : (N, 3)
            (Unused in this method, kept for interface consistency.)

        Returns
        -------
        Scalar tensor (zero if no data is available).
        """
        stage = self.get_active_stage(epoch)

        if stage.data_weight <= 0 or stage.data_coords is None:
            return torch.tensor(0.0, device=coords.device)

        # Build prediction tensor matching reference ordering
        # Expected order: [u, v, T, Bx, By]
        pred_fields = []
        for key in ["u", "v", "T", "Bx", "By"]:
            if key in predictions:
                pred_fields.append(predictions[key].unsqueeze(-1))
        if not pred_fields:
            return torch.tensor(0.0, device=coords.device)

        pred_tensor = torch.cat(pred_fields, dim=-1)
        ref = stage.data_values
        if ref is None:
            return torch.tensor(0.0, device=coords.device)

        # Align shapes
        n_fields = min(pred_tensor.shape[1], ref.shape[1])
        mse = torch.mean((pred_tensor[:, :n_fields] - ref[:, :n_fields]) ** 2)
        return stage.data_weight * mse

    def summary(self) -> List[Dict]:
        """Return a serialisable summary of all stages."""
        return [
            {
                "name": s.name,
                "epochs": s.epochs,
                "data_weight": s.data_weight,
                "has_data": s.data_coords is not None,
            }
            for s in self.stages
        ]
