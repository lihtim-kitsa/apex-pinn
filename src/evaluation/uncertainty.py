"""Multi-architecture ensemble uncertainty quantification.

Novel UQ approach: instead of Bayesian inference or MC-dropout, we
exploit the *structural diversity* of three fundamentally different
architectures (MLP, KAN, Transformer) trained on the same problem.

Key insight
-----------
When MLP, KAN, and Transformer all agree on a prediction → high
confidence.  Where they disagree → high epistemic uncertainty.  This
disagreement naturally correlates with difficult regions (boundary
layers, recirculation zones, electromagnetic coupling hotspots).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn


class MultiArchitectureUQ:
    """Compute uncertainty estimates from an ensemble of architectures.

    Parameters
    ----------
    models : dict mapping architecture name → trained model
        E.g. ``{"mlp": mlp_model, "kan": kan_model, "transformer": tr_model}``.
    """

    def __init__(
        self,
        models: Dict[str, nn.Module],
    ) -> None:
        self.models = models
        self.arch_names = list(models.keys())

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        coords: torch.Tensor,
        field_names: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """Generate predictions and pointwise uncertainty for each field.

        Parameters
        ----------
        coords : (N, input_dim)
            Evaluation coordinates.
        field_names : list of str, optional
            Which fields to compute UQ for.  Defaults to
            ``["u", "v", "T", "Bx", "By"]``.

        Returns
        -------
        dict mapping field_name → {
            "mean":  (N,) ensemble mean,
            "std":   (N,) ensemble std (= uncertainty),
            "predictions": dict mapping arch_name → (N,) prediction,
        }
        """
        if field_names is None:
            field_names = ["u", "v", "T", "Bx", "By"]

        # Collect predictions from each architecture
        all_preds: Dict[str, Dict[str, torch.Tensor]] = {
            field: {} for field in field_names
        }

        for arch_name, model in self.models.items():
            model.eval()
            fields = model(coords)
            for field in field_names:
                if field in fields:
                    all_preds[field][arch_name] = fields[field].detach()

        # Compute statistics
        result: Dict[str, Dict[str, torch.Tensor]] = {}
        for field in field_names:
            preds = all_preds[field]
            if not preds:
                continue

            stacked = torch.stack(list(preds.values()), dim=0)  # (K, N)
            result[field] = {
                "mean": stacked.mean(dim=0),
                "std": stacked.std(dim=0),
                "predictions": preds,
            }

        return result

    @torch.no_grad()
    def compute_agreement_map(
        self,
        coords: torch.Tensor,
        field_names: Optional[List[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute normalised agreement score ∈ [0, 1] per field per point.

        Score of 1 = perfect agreement; score of 0 = maximum disagreement.

        Parameters
        ----------
        coords : (N, input_dim)
        field_names : list of str, optional

        Returns
        -------
        dict mapping field_name → (N,) agreement scores.
        """
        uq = self.predict_with_uncertainty(coords, field_names)
        agreement: Dict[str, torch.Tensor] = {}

        for field, stats in uq.items():
            mean_abs = stats["mean"].abs() + 1e-10
            relative_std = stats["std"] / mean_abs
            # Map to [0, 1]: agreement = exp(-relative_std)
            agreement[field] = torch.exp(-relative_std)

        return agreement

    @torch.no_grad()
    def compute_calibration(
        self,
        coords: torch.Tensor,
        ref_fields: Dict[str, torch.Tensor],
        field_names: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Assess whether uncertainty correlates with actual errors.

        For each field, computes:
        - **coverage**: fraction of reference values within ±2σ of mean
        - **correlation**: Pearson correlation between std and |error|

        Parameters
        ----------
        coords : (N, input_dim)
        ref_fields : dict of reference values
        field_names : list of str, optional

        Returns
        -------
        dict mapping field_name → {"coverage", "correlation"}.
        """
        uq = self.predict_with_uncertainty(coords, field_names)
        calib: Dict[str, Dict[str, float]] = {}

        for field, stats in uq.items():
            if field not in ref_fields:
                continue
            ref = ref_fields[field]
            mean = stats["mean"]
            std = stats["std"]

            error = (mean - ref).abs()

            # Coverage: fraction within ±2σ
            within_2sigma = (error <= 2 * std + 1e-10).float()
            coverage = within_2sigma.mean().item()

            # Correlation between uncertainty and error
            if std.std() > 1e-10 and error.std() > 1e-10:
                std_centered = std - std.mean()
                err_centered = error - error.mean()
                corr = (
                    (std_centered * err_centered).mean()
                    / (std.std() * error.std() + 1e-10)
                ).item()
            else:
                corr = 0.0

            calib[field] = {
                "coverage_2sigma": coverage,
                "error_uncertainty_correlation": corr,
            }

        return calib
