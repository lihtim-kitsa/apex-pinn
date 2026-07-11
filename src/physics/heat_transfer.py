"""Heat-transfer (energy equation) residual for APEX-PINN.

Non-dimensional form
--------------------
    ∂T/∂t + u ∂T/∂x + v ∂T/∂y = (1 / (Re · Pr)) ∇²T + Ec · Φ_joule

where the Joule-heating source is

    Φ_joule = |J|² / (σ ρ cₚ)  ≈  (Ha² / Re) |J|²

in non-dimensional terms (Ec is the Eckert number, absorbed into
the coefficient for simplicity).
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


def heat_transfer_residual(
    fields: Dict[str, torch.Tensor],
    coords: torch.Tensor,
    Re: float = 100.0,
    Pr: float = 0.71,
    Ha: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Compute the energy-equation PDE residual.

    Parameters
    ----------
    fields : dict
        Must contain ``"u"``, ``"v"``, ``"T"``, ``"Bx"``, ``"By"``.
    coords : (N, >=3)
        ``(x, y, t, ...)``, with ``requires_grad=True``.
    Re, Pr, Ha : float
        Non-dimensional numbers.

    Returns
    -------
    dict with key ``"energy"`` → (N,) residual tensor.
    """
    u = fields["u"]
    v = fields["v"]
    T = fields["T"]
    Bx = fields.get("Bx", torch.zeros_like(T))
    By = fields.get("By", torch.zeros_like(T))

    if Re == 0.0 or Pr == 0.0:
        return {"energy": torch.zeros_like(T)}


    # ---- Temperature derivatives ----------------------------------------
    grad_T = _grad(T, coords)
    T_x, T_y, T_t = grad_T[:, 0], grad_T[:, 1], grad_T[:, 2]

    T_xx = _grad(T_x, coords)[:, 0]
    T_yy = _grad(T_y, coords)[:, 1]
    laplacian_T = T_xx + T_yy

    # ---- Joule heating source -------------------------------------------
    # Jz = ∂By/∂x − ∂Bx/∂y
    grad_Bx = _grad(Bx, coords)
    grad_By = _grad(By, coords)
    Jz = grad_By[:, 0] - grad_Bx[:, 1]

    joule_coeff = Ha ** 2 / Re if Ha > 0 else 0.0
    joule_source = joule_coeff * Jz ** 2

    # ---- Residual -------------------------------------------------------
    diffusion_coeff = 1.0 / (Re * Pr)

    res_energy = (
        T_t
        + u * T_x
        + v * T_y
        - diffusion_coeff * laplacian_T
        - joule_source
    )

    return {"energy": res_energy}
