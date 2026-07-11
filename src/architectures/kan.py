"""B-Spline Kolmogorov–Arnold Network (KAN) backbone for APEX-PINN.

Implements a KAN from scratch following the Kolmogorov–Arnold
representation theorem: instead of learning fixed weights with fixed
activations, KAN learns *univariate activation functions* on each edge
(implemented as B-spline curves).

Key design choices
------------------
* **B-spline basis** on every edge provides smooth, locally adaptive
  activation functions.
* **Grid refinement** allows progressive resolution increase during
  training (coarse → fine), mirroring multigrid ideas.
* **Layer normalisation** stabilises training without batch dependence.
"""

from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.architectures.base import PINNBackbone


class BSplineBasis(nn.Module):
    """Evaluate uniform cubic B-spline basis functions.

    Given *grid_size* interior knots on ``[lb, ub]``, this module
    evaluates the ``grid_size + 3`` (order-4) B-spline basis values for
    each scalar input.

    Parameters
    ----------
    grid_size : int
        Number of interior grid intervals.
    lower_bound : float
        Left boundary of the knot span.
    upper_bound : float
        Right boundary of the knot span.
    """

    def __init__(
        self,
        grid_size: int = 5,
        lower_bound: float = -3.0,
        upper_bound: float = 3.0,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.order = 3  # cubic
        num_knots = grid_size + 2 * self.order + 1
        knots = torch.linspace(lower_bound, upper_bound, num_knots)
        self.register_buffer("knots", knots)

    @property
    def num_bases(self) -> int:
        """Number of B-spline basis functions."""
        return self.grid_size + self.order

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate all basis functions at each point in *x*.

        Parameters
        ----------
        x : torch.Tensor, shape ``(...)``
            Arbitrary-shape tensor of scalar values.

        Returns
        -------
        torch.Tensor, shape ``(..., num_bases)``
            Basis function values.
        """
        x = x.unsqueeze(-1)  # (..., 1)
        knots = self.knots  # (K,)

        # Order-0 basis (piecewise constant)
        bases = ((x >= knots[:-1]) & (x < knots[1:])).float()  # (..., K-1)

        # Cox–de Boor recursion up to order 3
        for k in range(1, self.order + 1):
            left_num = x - knots[: -(k + 1)]
            left_den = knots[k:-1] - knots[: -(k + 1)]
            right_num = knots[k + 1 :] - x
            right_den = knots[k + 1 :] - knots[1:-k]

            left = torch.where(
                left_den.abs() > 1e-8,
                left_num / left_den * bases[..., :-1],
                torch.zeros_like(bases[..., :-1]),
            )
            right = torch.where(
                right_den.abs() > 1e-8,
                right_num / right_den * bases[..., 1:],
                torch.zeros_like(bases[..., 1:]),
            )
            bases = left + right

        return bases  # (..., num_bases)


class KANLayer(nn.Module):
    """Single Kolmogorov–Arnold layer.

    Each of the ``in_features × out_features`` *edges* carries its own
    learnable B-spline activation function plus a residual linear
    (SiLU-gated) path.

    Parameters
    ----------
    in_features : int
        Input dimensionality.
    out_features : int
        Output dimensionality.
    grid_size : int
        B-spline grid resolution.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.basis = BSplineBasis(grid_size=grid_size)
        num_bases = self.basis.num_bases

        # Spline coefficients: one set per edge
        self.coeff = nn.Parameter(
            torch.randn(out_features, in_features, num_bases)
            / math.sqrt(in_features * num_bases)
        )

        # Residual path: simple scaled SiLU
        self.residual_weight = nn.Parameter(
            torch.randn(out_features, in_features) / math.sqrt(in_features)
        )

        self.norm = nn.LayerNorm(out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape ``(N, in_features)``

        Returns
        -------
        torch.Tensor, shape ``(N, out_features)``
        """
        # Spline path
        basis_vals = self.basis(x)  # (N, in_features, num_bases)
        spline_out = torch.einsum(
            "oib,nib->no", self.coeff, basis_vals
        )  # (N, out_features)

        # Residual (SiLU-gated) path
        residual = F.silu(x)  # (N, in_features)
        res_out = F.linear(residual, self.residual_weight)  # (N, out_features)

        return self.norm(spline_out + res_out)


class BSplineKAN(PINNBackbone):
    """Full KAN backbone built from stacked ``KANLayer`` modules.

    Parameters
    ----------
    input_dim : int
        Raw input dimensionality.
    output_dim : int
        Raw output dimensionality.
    hidden_dims : list of int, optional
        Width of each hidden KAN layer.  Defaults to ``[64, 64, 64]``
        (KANs are parameter-heavier per-layer so we use narrower
        widths to match MLP parameter count).
    grid_size : int
        Initial B-spline grid resolution.
    """

    def __init__(
        self,
        input_dim: int = 6,
        output_dim: int = 6,
        hidden_dims: Optional[List[int]] = None,
        grid_size: int = 5,
    ) -> None:
        super().__init__(input_dim=input_dim, output_dim=output_dim)

        if hidden_dims is None:
            hidden_dims = [64, 64, 64]

        dims = [input_dim] + hidden_dims + [output_dim]
        layers: List[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(
                KANLayer(dims[i], dims[i + 1], grid_size=grid_size)
            )
        self.kan_layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.kan_layers[:-1]:
            x = layer(x)
        # Last layer without activation (raw output)
        return self.kan_layers[-1](x)

    # -----------------------------------------------------------------
    # Grid refinement  (called between training phases)
    # -----------------------------------------------------------------

    def refine_grid(self, new_grid_size: int) -> None:
        """Replace every B-spline basis with a finer grid.

        This re-initialises the basis knots but keeps the spline
        coefficients at their current magnitude (re-projected onto the
        new basis via least-squares would be ideal but is left for
        future work; simple re-init is sufficient with warm-start).

        Parameters
        ----------
        new_grid_size : int
            New grid resolution (must be > current).
        """
        for layer in self.kan_layers:
            if isinstance(layer, KANLayer):
                old_basis = layer.basis
                new_basis = BSplineBasis(
                    grid_size=new_grid_size,
                    lower_bound=old_basis.knots[0].item(),
                    upper_bound=old_basis.knots[-1].item(),
                )
                device = layer.coeff.device
                new_basis = new_basis.to(device)
                layer.basis = new_basis

                # Re-init coefficients for the new basis size
                num_bases = new_basis.num_bases
                layer.coeff = nn.Parameter(
                    torch.randn(
                        layer.out_features,
                        layer.in_features,
                        num_bases,
                        device=device,
                    )
                    / math.sqrt(layer.in_features * num_bases)
                )
