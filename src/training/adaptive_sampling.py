"""Residual-Adaptive Collocation (RAC) for APEX-PINN.

Implements the three-phase collocation strategy:

Phase 1 (uniform):           Fixed uniform sampling.
Phase 2 (residual-weighted): Points drawn proportionally to PDE
                              residual magnitude.
Phase 3 (mixed):             50% residual-weighted + 50% boundary-
                              focused.

The key idea is to *concentrate collocation points where the PDE is
hardest to satisfy*, dynamically shifting the computational budget to
regions with shocks, boundary layers, or strong coupling.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch


class AdaptiveCollocationSampler:
    """Generate collocation points with optional residual-adaptive refinement.

    Parameters
    ----------
    domain : dict
        ``{"x": [x0, x1], "y": [y0, y1]}``.
    t_range : tuple of float
        ``(t_start, t_end)``.
    phases : list of dict
        Phase definitions, each with keys ``epoch``, ``n_interior``,
        ``mode`` (``"uniform"`` | ``"residual_weighted"`` | ``"mixed"``).
    alpha : float
        Exponent for residual weighting: ``P(x) ∝ |R(x)|^α``.
    device : torch.device or str
        Target device.
    """

    def __init__(
        self,
        domain: Dict[str, List[float]],
        t_range: Tuple[float, float] = (0.0, 1.0),
        phases: Optional[List[Dict]] = None,
        alpha: float = 1.0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.domain = domain
        self.t_range = t_range
        self.alpha = alpha
        self.device = torch.device(device)

        # Default phases
        self.phases = phases or [
            {"epoch": 0, "n_interior": 5000, "mode": "uniform"},
            {"epoch": 2000, "n_interior": 10000, "mode": "residual_weighted"},
            {"epoch": 5000, "n_interior": 15000, "mode": "mixed"},
        ]

        # Sort phases by epoch
        self.phases.sort(key=lambda p: p["epoch"])

        # Cache for residual-weighted sampling
        self._candidate_pool: Optional[torch.Tensor] = None
        self._residual_weights: Optional[torch.Tensor] = None

    def _get_active_phase(self, epoch: int) -> Dict:
        """Return the phase config active at the given epoch."""
        active = self.phases[0]
        for phase in self.phases:
            if epoch >= phase["epoch"]:
                active = phase
        return active

    def sample_interior(
        self,
        n: int,
        epoch: int = 0,
    ) -> torch.Tensor:
        """Sample interior collocation points.

        Parameters
        ----------
        n : int
            Number of points (overridden by the active phase config).
        epoch : int
            Current training epoch (determines sampling strategy).

        Returns
        -------
        (N, 3)  ``[x, y, t]`` tensor with ``requires_grad=True``.
        """
        phase = self._get_active_phase(epoch)
        n = phase.get("n_interior", n)
        mode = phase.get("mode", "uniform")

        if mode == "uniform" or self._residual_weights is None:
            points = self._uniform_sample(n)
        elif mode == "residual_weighted":
            points = self._residual_sample(n)
        elif mode == "mixed":
            n_res = n // 2
            n_uni = n - n_res
            pts_res = self._residual_sample(n_res)
            pts_uni = self._uniform_sample(n_uni)
            points = torch.cat([pts_res, pts_uni], dim=0)
        else:
            points = self._uniform_sample(n)

        return points.requires_grad_(True)

    def sample_boundary(self, n_per_side: int = 250) -> torch.Tensor:
        """Sample points on the domain boundary (4 sides).

        Returns ``(4 * n_per_side, 3)`` with ``requires_grad=True``.
        """
        x0, x1 = self.domain["x"]
        y0, y1 = self.domain["y"]
        t0, t1 = self.t_range

        sides = []
        for _ in range(n_per_side):
            t = torch.rand(1, device=self.device) * (t1 - t0) + t0

        # Bottom: y = y0
        t_vals = torch.rand(n_per_side, 1, device=self.device) * (t1 - t0) + t0
        x_vals = torch.rand(n_per_side, 1, device=self.device) * (x1 - x0) + x0
        sides.append(torch.cat([x_vals, torch.full_like(x_vals, y0), t_vals], dim=1))

        # Top: y = y1
        sides.append(torch.cat([x_vals, torch.full_like(x_vals, y1), t_vals], dim=1))

        # Left: x = x0
        y_vals = torch.rand(n_per_side, 1, device=self.device) * (y1 - y0) + y0
        sides.append(torch.cat([torch.full_like(y_vals, x0), y_vals, t_vals], dim=1))

        # Right: x = x1
        sides.append(torch.cat([torch.full_like(y_vals, x1), y_vals, t_vals], dim=1))

        return torch.cat(sides, dim=0).requires_grad_(True)

    def sample_initial(self, n: int = 500) -> torch.Tensor:
        """Sample points at t = t_start.

        Returns ``(n, 3)`` with ``requires_grad=True``.
        """
        x0, x1 = self.domain["x"]
        y0, y1 = self.domain["y"]
        t0 = self.t_range[0]

        x = torch.rand(n, 1, device=self.device) * (x1 - x0) + x0
        y = torch.rand(n, 1, device=self.device) * (y1 - y0) + y0
        t = torch.full((n, 1), t0, device=self.device)
        return torch.cat([x, y, t], dim=1).requires_grad_(True)

    # -----------------------------------------------------------------
    # Residual-based resampling
    # -----------------------------------------------------------------

    def update_residuals(
        self,
        points: torch.Tensor,
        residual_magnitudes: torch.Tensor,
    ) -> None:
        """Store residual info for weighted resampling.

        Parameters
        ----------
        points : (M, 3)
            The points at which residuals were evaluated.
        residual_magnitudes : (M,)
            Total residual magnitude at each point.
        """
        self._candidate_pool = points.detach().clone()
        weights = residual_magnitudes.detach().abs() ** self.alpha
        weights = weights / (weights.sum() + 1e-10)
        self._residual_weights = weights

    def _uniform_sample(self, n: int) -> torch.Tensor:
        x0, x1 = self.domain["x"]
        y0, y1 = self.domain["y"]
        t0, t1 = self.t_range

        x = torch.rand(n, 1, device=self.device) * (x1 - x0) + x0
        y = torch.rand(n, 1, device=self.device) * (y1 - y0) + y0
        t = torch.rand(n, 1, device=self.device) * (t1 - t0) + t0
        return torch.cat([x, y, t], dim=1)

    def _residual_sample(self, n: int) -> torch.Tensor:
        """Sample from the candidate pool weighted by residual magnitude."""
        if self._candidate_pool is None or self._residual_weights is None:
            return self._uniform_sample(n)

        indices = torch.multinomial(
            self._residual_weights,
            num_samples=min(n, len(self._residual_weights)),
            replacement=True,
        )
        sampled = self._candidate_pool[indices]

        # Add small perturbation to avoid exact duplicates
        noise_scale = 0.01
        x_range = self.domain["x"][1] - self.domain["x"][0]
        y_range = self.domain["y"][1] - self.domain["y"][0]
        t_range = self.t_range[1] - self.t_range[0]

        noise = torch.randn_like(sampled) * noise_scale
        noise[:, 0] *= x_range
        noise[:, 1] *= y_range
        noise[:, 2] *= t_range
        sampled = sampled + noise

        # Clamp to domain
        sampled[:, 0].clamp_(self.domain["x"][0], self.domain["x"][1])
        sampled[:, 1].clamp_(self.domain["y"][0], self.domain["y"][1])
        sampled[:, 2].clamp_(self.t_range[0], self.t_range[1])

        return sampled
