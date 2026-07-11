"""Electromagnetic induction-equation residual for APEX-PINN.

Non-dimensional form (2-D)
--------------------------
    ∂B/∂t = ∇ × (u × B)  +  (1 / Rem) ∇²B

In 2-D the magnetic field ``B = (Bx, By)`` lives in the plane and the
induction equation splits into two scalar equations:

    ∂Bx/∂t + u ∂Bx/∂x + v ∂Bx/∂y  =  Bx ∂u/∂x + By ∂u/∂y + (1/Rem) ∇²Bx
    ∂By/∂t + u ∂By/∂x + v ∂By/∂y  =  Bx ∂v/∂x + By ∂v/∂y + (1/Rem) ∇²By

Plus the solenoidal constraint  ∇·B = 0  (enforced architecturally by
the hard-constraint layer when enabled).
"""

from __future__ import annotations

from typing import Dict

import torch


def _grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if y.dim() == 1:
        y = y.unsqueeze(-1)
    return torch.autograd.grad(
        y, x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
    )[0]


def electromagnetics_residuals(
    fields: Dict[str, torch.Tensor],
    coords: torch.Tensor,
    Rem: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Compute magnetic induction PDE residuals.

    Parameters
    ----------
    fields : dict
        Must contain ``"u"``, ``"v"``, ``"Bx"``, ``"By"``.
    coords : (N, >=3)
        ``(x, y, t, ...)``, with ``requires_grad=True``.
    Rem : float
        Magnetic Reynolds number.

    Returns
    -------
    dict with keys ``"induction_x"``, ``"induction_y"``,
    ``"div_B"`` residuals, each (N,).
    """
    u = fields["u"]
    v = fields["v"]
    Bx = fields["Bx"]
    By = fields["By"]

    if Rem == 0.0:
        return {
            "induction_x": torch.zeros_like(u),
            "induction_y": torch.zeros_like(u),
            "div_B": torch.zeros_like(u),
        }


    # Velocity gradients (needed for stretching term)
    grad_u = _grad(u, coords)
    grad_v = _grad(v, coords)
    u_x, u_y = grad_u[:, 0], grad_u[:, 1]
    v_x, v_y = grad_v[:, 0], grad_v[:, 1]

    # Bx derivatives
    grad_Bx = _grad(Bx, coords)
    Bx_x, Bx_y, Bx_t = grad_Bx[:, 0], grad_Bx[:, 1], grad_Bx[:, 2]
    Bx_xx = _grad(Bx_x, coords)[:, 0]
    Bx_yy = _grad(Bx_y, coords)[:, 1]

    # By derivatives
    grad_By = _grad(By, coords)
    By_x, By_y, By_t = grad_By[:, 0], grad_By[:, 1], grad_By[:, 2]
    By_xx = _grad(By_x, coords)[:, 0]
    By_yy = _grad(By_y, coords)[:, 1]

    diffusion = 1.0 / Rem

    # Induction-x:  ∂Bx/∂t + (u·∇)Bx − (B·∇)u − (1/Rem)∇²Bx = 0
    res_ind_x = (
        Bx_t
        + u * Bx_x + v * Bx_y       # advection
        - Bx * u_x - By * u_y        # stretching
        - diffusion * (Bx_xx + Bx_yy)
    )

    # Induction-y:  ∂By/∂t + (u·∇)By − (B·∇)v − (1/Rem)∇²By = 0
    res_ind_y = (
        By_t
        + u * By_x + v * By_y
        - Bx * v_x - By * v_y
        - diffusion * (By_xx + By_yy)
    )

    # Solenoidal constraint (monitoring; should be ≈0 if hard constraints ON)
    div_B = Bx_x + By_y

    return {
        "induction_x": res_ind_x,
        "induction_y": res_ind_y,
        "div_B": div_B,
    }
