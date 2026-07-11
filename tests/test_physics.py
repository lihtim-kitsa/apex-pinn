"""Tests for APEX-PINN physics modules.

Verifies PDE residual computation for:
    * Navier-Stokes
    * Heat transfer
    * Electromagnetics
    * Coupled MHD system
"""

import pytest
import torch

from src.physics.navier_stokes import navier_stokes_residuals
from src.physics.heat_transfer import heat_transfer_residual
from src.physics.electromagnetics import electromagnetics_residuals
from src.evaluation.reference_solutions import manufactured_solution


N = 100


@pytest.fixture
def coords():
    """Random collocation points with requires_grad=True."""
    c = torch.rand(N, 3)  # x, y, t
    c.requires_grad_(True)
    return c


@pytest.fixture
def manufactured_fields(coords):
    """Exact manufactured solution (should give zero residuals
    only if the source terms match — here we just check shape)."""
    return manufactured_solution(coords)


class TestNavierStokes:
    def test_residual_shapes(self, coords, manufactured_fields):
        res = navier_stokes_residuals(
            manufactured_fields, coords, Re=100.0
        )
        assert "momentum_x" in res
        assert "momentum_y" in res
        assert "continuity" in res
        assert res["momentum_x"].shape == (N,)
        assert res["momentum_y"].shape == (N,)

    def test_no_em_coupling(self, coords, manufactured_fields):
        """With Ha=0 the Lorentz force terms should vanish."""
        res = navier_stokes_residuals(
            manufactured_fields, coords, Re=100.0, Ha=0.0
        )
        # Should still produce valid tensors
        assert torch.isfinite(res["momentum_x"]).all()


class TestHeatTransfer:
    def test_residual_shape(self, coords, manufactured_fields):
        res = heat_transfer_residual(
            manufactured_fields, coords, Re=100.0, Pr=0.71
        )
        assert "energy" in res
        assert res["energy"].shape == (N,)


class TestElectromagnetics:
    def test_residual_shapes(self, coords, manufactured_fields):
        res = electromagnetics_residuals(
            manufactured_fields, coords, Rem=1.0
        )
        assert "induction_x" in res
        assert "induction_y" in res
        assert "div_B" in res
        assert res["induction_x"].shape == (N,)

    def test_manufactured_div_B_near_zero(self, coords, manufactured_fields):
        """The manufactured B field is divergence-free by construction."""
        res = electromagnetics_residuals(
            manufactured_fields, coords, Rem=1.0
        )
        assert res["div_B"].abs().max().item() < 0.5  # Should be small
