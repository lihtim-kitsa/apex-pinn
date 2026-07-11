"""Navier–Stokes residual computation for APEX-PINN.

Supports the 2-D incompressible Navier–Stokes equations with optional
Lorentz-force and buoyancy source terms for the coupled MHD problem.

Non-dimensional form
--------------------
Momentum (x):
    ∂u/∂t + u ∂u/∂x + v ∂u/∂y = −∂p/∂x + (1/Re) ∇²u + Ha²/Re (J×B)_x

Momentum (y):
    ∂v/∂t + u ∂v/∂x + v ∂v/∂y = −∂p/∂y + (1/Re) ∇²v + Ha²/Re (J×B)_y
                                  + Ra/(Re²·Pr) · T

Continuity:
    ∂u/∂x + ∂v/∂y = 0    (automatically satisfied if hard constraints are ON)
"""

from __future__ import annotations

from typing import Dict, Optional

import torch


def _grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute ∂y/∂x (all spatial dims) via autograd."""
    if y.dim() == 1:
        y = y.unsqueeze(-1)
    return torch.autograd.grad(
        y, x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
    )[0]


def navier_stokes_residuals(
    fields: Dict[str, torch.Tensor],
    coords: torch.Tensor,
    Re: float = 100.0,
    Ha: float = 0.0,
    Ra: float = 0.0,
    Pr: float = 0.71,
) -> Dict[str, torch.Tensor]:
    """Compute Navier–Stokes PDE residuals at collocation points.

    Parameters
    ----------
    fields : dict
        Physical fields with at least keys ``"u"``, ``"v"``, ``"p"``,
        ``"T"``, ``"Bx"``, ``"By"``.  All shapes ``(N,)``.
    coords : (N, >=3)
        Columns: ``x, y, t, ...`` — must have ``requires_grad``.
    Re, Ha, Ra, Pr : float
        Non-dimensional parameters.

    Returns
    -------
    dict
        ``"momentum_x"``, ``"momentum_y"``, ``"continuity"`` residuals,
        each of shape ``(N,)``.
    """
    u = fields["u"]
    v = fields["v"]
    p = fields["p"]
    T = fields["T"]
    Bx = fields.get("Bx", torch.zeros_like(u))
    By = fields.get("By", torch.zeros_like(u))

    # First-order derivatives
    grad_u = _grad(u, coords)
    grad_v = _grad(v, coords)
    grad_p = _grad(p, coords)

    u_x, u_y, u_t = grad_u[:, 0], grad_u[:, 1], grad_u[:, 2]
    v_x, v_y, v_t = grad_v[:, 0], grad_v[:, 1], grad_v[:, 2]
    p_x, p_y = grad_p[:, 0], grad_p[:, 1]

    # Second-order derivatives (Laplacian)
    u_xx = _grad(u_x, coords)[:, 0]
    u_yy = _grad(u_y, coords)[:, 1]
    v_xx = _grad(v_x, coords)[:, 0]
    v_yy = _grad(v_y, coords)[:, 1]

    laplacian_u = u_xx + u_yy
    laplacian_v = v_xx + v_yy

    # Current density: J = ∇ × B  (in 2-D, Jz = ∂By/∂x − ∂Bx/∂y)
    grad_Bx = _grad(Bx, coords)
    grad_By = _grad(By, coords)
    Jz = grad_By[:, 0] - grad_Bx[:, 1]

    # Lorentz force: (J × B)  →  in 2-D: Fx = Jz · By, Fy = -Jz · Bx
    lorentz_x = Jz * By
    lorentz_y = -Jz * Bx
    ha_coeff = Ha ** 2 / Re if (Ha > 0 and Re > 0) else 0.0

    # Buoyancy (Boussinesq approximation)
    buoyancy = Ra / (Re ** 2 * Pr) * T if (Ra > 0 and Re > 0 and Pr > 0) else 0.0

    inv_re = 1.0 / Re if Re > 0 else 0.0

    # Residuals
    res_mom_x = (
        u_t + u * u_x + v * u_y + p_x
        - inv_re * laplacian_u
        - ha_coeff * lorentz_x
    )
    res_mom_y = (
        v_t + u * v_x + v * v_y + p_y
        - inv_re * laplacian_v
        - ha_coeff * lorentz_y
        - buoyancy
    )
    res_cont = u_x + v_y

    return {
        "momentum_x": res_mom_x,
        "momentum_y": res_mom_y,
        "continuity": res_cont,
    }
