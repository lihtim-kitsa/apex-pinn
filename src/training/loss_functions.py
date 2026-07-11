"""Multi-task loss balancing with optional learnable weights.

Implements two strategies:

1. **Fixed weights**: manually specified per-residual weights.
2. **GradNorm-inspired learnable weights**: each task's weight is a
   ``log σ`` parameter; the effective weight is ``1 / (2σ²)`` and the
   loss includes a ``log σ`` regulariser to prevent all weights from
   collapsing to zero.

Reference: Kendall et al., "Multi-Task Learning Using Uncertainty to
Weigh Losses for Scene Geometry and Semantics" (CVPR 2018).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn


class MultiTaskLoss(nn.Module):
    """Aggregate per-PDE residual losses into a single scalar.

    Parameters
    ----------
    task_names : list of str
        Names of the individual loss components (e.g.
        ``["momentum_x", "momentum_y", "continuity", ...]``).
    initial_weights : dict, optional
        Starting weight for each task.  Missing tasks default to 1.0.
    learnable : bool
        If ``True``, weights are optimised jointly with the network.
    """

    def __init__(
        self,
        task_names: List[str],
        initial_weights: Optional[Dict[str, float]] = None,
        learnable: bool = True,
    ) -> None:
        super().__init__()
        self.task_names = task_names
        self.learnable = learnable

        initial_weights = initial_weights or {}

        if learnable:
            # log-variance parameterisation: w_eff = 1 / (2·exp(log_var))
            log_vars: Dict[str, nn.Parameter] = {}
            for name in task_names:
                w0 = initial_weights.get(name, 1.0)
                # Initialise log_var so that w_eff ≈ w0
                # w_eff = 1/(2·exp(lv))  ⟹  lv = log(1/(2·w0))
                lv = torch.log(torch.tensor(1.0 / (2.0 * w0 + 1e-8)))
                log_vars[name] = nn.Parameter(lv)
            self.log_vars = nn.ParameterDict(log_vars)
        else:
            self.fixed_weights: Dict[str, float] = {
                name: initial_weights.get(name, 1.0) for name in task_names
            }

    def forward(
        self,
        losses: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Compute the weighted total loss.

        Parameters
        ----------
        losses : dict
            Per-task MSE losses (scalar tensors).

        Returns
        -------
        dict
            All individual (weighted) losses plus ``"total"`` and,
            if learnable, ``"effective_weights"``.
        """
        result: Dict[str, torch.Tensor] = {}
        total = torch.tensor(0.0, device=next(iter(losses.values())).device)

        if self.learnable:
            eff_weights: Dict[str, float] = {}
            for name in self.task_names:
                if name not in losses:
                    continue
                log_var = self.log_vars[name]
                precision = torch.exp(-log_var)  # 1 / σ²
                weighted = 0.5 * precision * losses[name] + 0.5 * log_var
                result[name] = weighted
                total = total + weighted
                eff_weights[name] = (0.5 * precision).item()
            result["effective_weights"] = eff_weights  # type: ignore[assignment]
        else:
            for name in self.task_names:
                if name not in losses:
                    continue
                w = self.fixed_weights.get(name, 1.0)
                weighted = w * losses[name]
                result[name] = weighted
                total = total + weighted

        result["total"] = total
        return result

    def get_weights_summary(self) -> Dict[str, float]:
        """Return current effective weights as plain floats (for logging)."""
        if self.learnable:
            return {
                name: (0.5 * torch.exp(-self.log_vars[name])).item()
                for name in self.task_names
            }
        return dict(self.fixed_weights)
