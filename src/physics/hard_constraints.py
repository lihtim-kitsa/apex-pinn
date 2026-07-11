"""Architecture-agnostic hard-constraint enforcement layer.

This module is the **key novelty** of APEX-PINN: a differentiable
post-processing layer that converts raw network outputs into
physically admissible fields, regardless of the backbone used.

Hard constraints enforced
-------------------------
1. **Divergence-free velocity** via the stream-function formulation:
   ``u = ∂ψ/∂y``, ``v = −∂ψ/∂x``  ⟹  ``∇·u = 0`` by construction.

2. **Divergence-free magnetic field** via the vector-potential
   formulation (in 2-D the potential is a scalar):
   ``Bx = ∂A/∂y``, ``By = −∂A/∂x``  ⟹  ``∇·B = 0`` by construction.

3. **Boundary condition lifting**: an optional distance-function
   multiplier that forces Dirichlet BCs to be satisfied exactly.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def _grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute ``∂y/∂x`` using autograd, summing over batch.

    Parameters
    ----------
    y : (N, 1) or (N,)
        Scalar field evaluated at collocation points.
    x : (N, D)
        Inputs that ``y`` was computed from (must have ``requires_grad``).

    Returns
    -------
    (N, D)
        Gradient ``∂y/∂xᵢ`` for each input dimension.
    """
    if y.dim() == 1:
        y = y.unsqueeze(-1)
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
    )[0]


class HardConstraintLayer(nn.Module):
    """Convert raw network output to physically admissible fields.

    The raw network output has ``output_dim`` channels.  This layer
    interprets them as follows (for the full coupled MHD problem):

    ========  =====  ====================================
    Channel   Name   Interpretation
    ========  =====  ====================================
    0         ψ      Stream function (velocity potential)
    1         p      Pressure (direct output)
    2         T      Temperature (direct output)
    3         A      Magnetic vector potential (scalar)
    4         aux1   Reserved / unused
    5         aux2   Reserved / unused
    ========  =====  ====================================

    Parameters
    ----------
    div_free_velocity : bool
        Derive (u, v) from ψ to enforce ∇·u = 0.
    div_free_B : bool
        Derive (Bx, By) from A to enforce ∇·B = 0.
    enforce_bc : bool
        Multiply outputs by a distance function to enforce Dirichlet
        boundary conditions exactly.
    domain : dict, optional
        ``{"x": [x0, x1], "y": [y0, y1]}`` for boundary distance calc.
    """

    def __init__(
        self,
        div_free_velocity: bool = True,
        div_free_B: bool = True,
        enforce_bc: bool = False,
        domain: dict | None = None,
    ) -> None:
        super().__init__()
        self.div_free_velocity = div_free_velocity
        self.div_free_B = div_free_B
        self.enforce_bc = enforce_bc
        self.domain = domain or {"x": [0.0, 1.0], "y": [0.0, 1.0]}

    def forward(
        self,
        raw: torch.Tensor,
        coords: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Apply hard constraints and return named physical fields.

        Parameters
        ----------
        raw : (N, output_dim)
            Raw backbone output.
        coords : (N, >=2)
            Spatial coordinates; columns 0 and 1 are ``x`` and ``y``.
            **Must** have ``requires_grad=True``.

        Returns
        -------
        dict mapping field name → (N,) tensor.
        """
        psi = raw[:, 0]  # stream function
        p = raw[:, 1]    # pressure
        T = raw[:, 2]    # temperature
        A = raw[:, 3]    # magnetic vector potential

        fields: Dict[str, torch.Tensor] = {}

        # ---- Velocity (divergence-free) ---------------------------------
        if self.div_free_velocity:
            grad_psi = _grad(psi, coords)  # (N, D)
            u = grad_psi[:, 1]             # ∂ψ/∂y
            v = -grad_psi[:, 0]            # −∂ψ/∂x
        else:
            # Fallback: treat channels 0, 1 as direct u, v
            u = raw[:, 0]
            v = raw[:, 1]
        fields["u"] = u
        fields["v"] = v
        fields["psi"] = psi

        # ---- Pressure & temperature (direct) ----------------------------
        fields["p"] = p
        fields["T"] = T

        # ---- Magnetic field (divergence-free) ---------------------------
        if self.div_free_B:
            grad_A = _grad(A, coords)  # (N, D)
            Bx = grad_A[:, 1]          # ∂A/∂y
            By = -grad_A[:, 0]         # −∂A/∂x
        else:
            Bx = raw[:, 4] if raw.shape[1] > 4 else torch.zeros_like(p)
            By = raw[:, 5] if raw.shape[1] > 5 else torch.zeros_like(p)
        fields["Bx"] = Bx
        fields["By"] = By
        fields["A"] = A

        # ---- Optional: boundary-condition lifting -----------------------
        if self.enforce_bc:
            dist = self._boundary_distance(coords)
            for key in ("u", "v", "T"):
                fields[key] = fields[key] * dist

        return fields

    def _boundary_distance(self, coords: torch.Tensor) -> torch.Tensor:
        """Smooth distance function that is zero on the domain boundary.

        Uses the product ``d(x) = (x−x0)(x1−x) · (y−y0)(y1−y)``
        normalised to [0, 1].
        """
        x = coords[:, 0]
        y = coords[:, 1]
        x0, x1 = self.domain["x"]
        y0, y1 = self.domain["y"]

        dx = (x - x0) * (x1 - x)
        dy = (y - y0) * (y1 - y)
        dist = dx * dy

        # Normalise so max ≈ 1
        max_val = ((x1 - x0) / 2) ** 2 * ((y1 - y0) / 2) ** 2
        return dist / (max_val + 1e-8)
