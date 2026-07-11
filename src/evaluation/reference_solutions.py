"""Analytical and numerical reference solutions for APEX-PINN benchmarks.

Provides closed-form or semi-analytical solutions for validation:
    * B1: Lid-driven cavity (Ghia et al. 1982 benchmark data)
    * B3: Hartmann channel flow (exact analytical)
    * Manufactured solutions for testing
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch


# =====================================================================
# B3: Hartmann channel flow  (exact solution)
# =====================================================================

def hartmann_flow(
    y: torch.Tensor,
    Ha: float = 10.0,
    U_wall: float = 1.0,
    B0: float = 1.0,
    half_width: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """Exact Hartmann flow solution in a channel.

    The flow is between two parallel plates at ``y = ±half_width``
    driven by a pressure gradient with an imposed transverse magnetic
    field ``B0``.

    Parameters
    ----------
    y : (N,)
        Cross-channel coordinate (centered at 0).
    Ha : float
        Hartmann number.
    U_wall : float
        Velocity scale.
    B0 : float
        Applied magnetic field magnitude.
    half_width : float
        Channel half-width.

    Returns
    -------
    dict
        ``"u"`` (streamwise velocity), ``"Bx_induced"`` (induced field).
    """
    # Normalised coordinate
    eta = y / half_width

    # Velocity profile: u(y) = U * [1 - cosh(Ha·η) / cosh(Ha)]
    cosh_Ha = torch.cosh(torch.tensor(Ha))
    u = U_wall * (1.0 - torch.cosh(Ha * eta) / cosh_Ha)

    # Induced magnetic field: Bx_ind ∝ [η - sinh(Ha·η) / (Ha·cosh(Ha))]
    sinh_Ha_eta = torch.sinh(Ha * eta)
    Bx_ind = B0 * (eta - sinh_Ha_eta / (Ha * cosh_Ha))

    return {"u": u, "Bx_induced": Bx_ind}


# =====================================================================
# B1: Lid-driven cavity  (Ghia et al. 1982 benchmark data)
# =====================================================================

# Velocity u along vertical centreline (x = 0.5) for Re = 100
_GHIA_RE100_Y = [
    0.0000, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813,
    0.4531, 0.5000, 0.6172, 0.7344, 0.8516, 0.9531, 0.9609,
    0.9688, 0.9766, 1.0000,
]
_GHIA_RE100_U = [
    0.0000, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150,
    -0.15662, -0.21090, -0.20581, -0.13641, 0.00332, 0.23151,
    0.68717, 0.73722, 0.78871, 0.84123, 1.00000,
]

# Velocity v along horizontal centreline (y = 0.5) for Re = 100
_GHIA_RE100_X = [
    0.0000, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266,
    0.2344, 0.5000, 0.8047, 0.8594, 0.9063, 0.9453, 0.9531,
    0.9609, 0.9688, 1.0000,
]
_GHIA_RE100_V = [
    0.0000, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077,
    0.17507, 0.17527, 0.05454, -0.24533, -0.22445, -0.16914,
    -0.10313, -0.08864, -0.07391, -0.05906, 0.00000,
]


def ghia_benchmark(Re: float = 100.0) -> Dict[str, Dict[str, torch.Tensor]]:
    """Return Ghia et al. (1982) benchmark data for lid-driven cavity.

    Currently only Re=100 is provided.  Returns coordinates and
    velocities along the centrelines.

    Returns
    -------
    dict with keys ``"centreline_u"`` and ``"centreline_v"``, each
    containing ``"coords"`` and ``"values"`` tensors.
    """
    if Re != 100.0:
        raise NotImplementedError(
            f"Ghia benchmark data only available for Re=100 (got Re={Re})."
        )

    return {
        "centreline_u": {
            "coords": torch.tensor(_GHIA_RE100_Y, dtype=torch.float32),
            "values": torch.tensor(_GHIA_RE100_U, dtype=torch.float32),
        },
        "centreline_v": {
            "coords": torch.tensor(_GHIA_RE100_X, dtype=torch.float32),
            "values": torch.tensor(_GHIA_RE100_V, dtype=torch.float32),
        },
    }


# =====================================================================
# Manufactured solution  (for testing)
# =====================================================================

def manufactured_solution(
    coords: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """A smooth manufactured solution for debugging.

    The solution is chosen so that all fields are smooth and bounded,
    making it easy to verify PDE residual computation.

    Parameters
    ----------
    coords : (N, >=3)
        ``(x, y, t)`` coordinates.

    Returns
    -------
    dict
        Exact field values ``u, v, p, T, Bx, By``.
    """
    x = coords[:, 0]
    y = coords[:, 1]
    t = coords[:, 2]
    pi = torch.pi

    # Velocity (divergence-free by construction via stream function)
    psi = torch.sin(pi * x) * torch.sin(pi * y) * torch.cos(t)
    u = pi * torch.sin(pi * x) * torch.cos(pi * y) * torch.cos(t)
    v = -pi * torch.cos(pi * x) * torch.sin(pi * y) * torch.cos(t)

    p = torch.cos(pi * x) * torch.cos(pi * y) * torch.cos(t)
    T = torch.sin(pi * x) * torch.sin(pi * y) * (1.0 + 0.5 * torch.sin(t))

    # Magnetic field (divergence-free via vector potential)
    A = torch.sin(2 * pi * x) * torch.sin(2 * pi * y) * torch.exp(-t)
    Bx = 2 * pi * torch.sin(2 * pi * x) * torch.cos(2 * pi * y) * torch.exp(-t)
    By = -2 * pi * torch.cos(2 * pi * x) * torch.sin(2 * pi * y) * torch.exp(-t)

    return {
        "u": u, "v": v, "p": p, "T": T,
        "Bx": Bx, "By": By, "psi": psi, "A": A,
    }


def generate_reference_grid(
    nx: int = 64,
    ny: int = 64,
    nt: int = 10,
    domain: Dict[str, Tuple[float, float]] | None = None,
    t_range: Tuple[float, float] = (0.0, 1.0),
    device: str = "cpu",
) -> torch.Tensor:
    """Create a uniform evaluation grid.

    Returns
    -------
    (nx*ny*nt, 3) tensor of ``(x, y, t)`` coordinates.
    """
    domain = domain or {"x": (0.0, 1.0), "y": (0.0, 1.0)}
    xs = torch.linspace(*domain["x"], nx, device=device)
    ys = torch.linspace(*domain["y"], ny, device=device)
    ts = torch.linspace(*t_range, nt, device=device)

    grid = torch.stack(torch.meshgrid(xs, ys, ts, indexing="ij"), dim=-1)
    return grid.reshape(-1, 3)
