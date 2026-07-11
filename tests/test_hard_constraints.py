"""Tests for hard constraint enforcement.

Verifies that the stream-function and vector-potential formulations
produce exactly divergence-free velocity and magnetic fields.
"""

import pytest
import torch

from src.architectures.mlp import FourierMLP
from src.physics.hard_constraints import HardConstraintLayer


N = 200


@pytest.fixture
def coords():
    c = torch.rand(N, 3, requires_grad=True)  # x, y, t
    return c


@pytest.fixture
def raw_output():
    """Simulate raw backbone output (6 channels)."""
    return torch.randn(N, 6)


class TestDivFreeVelocity:
    """When div_free_velocity=True, ∇·u must be zero to machine precision."""

    def test_divergence_is_zero(self, coords):
        """Build a model with hard constraints and verify ∇·u ≈ 0."""
        backbone = FourierMLP(input_dim=3, output_dim=6)
        constraint = HardConstraintLayer(
            div_free_velocity=True, div_free_B=False
        )
        raw = backbone(coords)
        fields = constraint(raw, coords)

        u = fields["u"]
        v = fields["v"]

        # Compute ∇·u = ∂u/∂x + ∂v/∂y
        grad_u = torch.autograd.grad(
            u.sum(), coords, create_graph=True
        )[0]
        grad_v = torch.autograd.grad(
            v.sum(), coords, create_graph=True
        )[0]
        div_u = grad_u[:, 0] + grad_v[:, 1]

        # Should be zero to machine precision
        assert div_u.abs().max().item() < 1e-4, (
            f"Divergence of velocity not zero: max|∇·u| = {div_u.abs().max().item()}"
        )


class TestDivFreeMagneticField:
    """When div_free_B=True, ∇·B must be zero to machine precision."""

    def test_divergence_is_zero(self, coords):
        backbone = FourierMLP(input_dim=3, output_dim=6)
        constraint = HardConstraintLayer(
            div_free_velocity=False, div_free_B=True
        )
        raw = backbone(coords)
        fields = constraint(raw, coords)

        Bx = fields["Bx"]
        By = fields["By"]

        grad_Bx = torch.autograd.grad(
            Bx.sum(), coords, create_graph=True
        )[0]
        grad_By = torch.autograd.grad(
            By.sum(), coords, create_graph=True
        )[0]
        div_B = grad_Bx[:, 0] + grad_By[:, 1]

        assert div_B.abs().max().item() < 1e-4, (
            f"Divergence of B not zero: max|∇·B| = {div_B.abs().max().item()}"
        )


class TestSoftConstraints:
    """When hard constraints are OFF, divergence is NOT enforced."""

    def test_divergence_not_enforced(self, coords):
        backbone = FourierMLP(input_dim=3, output_dim=6)
        constraint = HardConstraintLayer(
            div_free_velocity=False, div_free_B=False
        )
        raw = backbone(coords)
        fields = constraint(raw, coords)
        # u and v are just raw outputs — no guarantee of div-free
        assert "u" in fields
        assert "v" in fields


class TestBoundaryDistance:
    def test_zero_on_boundary(self):
        """Distance function should be zero on domain edges."""
        constraint = HardConstraintLayer(
            div_free_velocity=False, div_free_B=False,
            enforce_bc=True,
            domain={"x": [0.0, 1.0], "y": [0.0, 1.0]},
        )
        # Points on the left boundary (x=0)
        bc_coords = torch.tensor([
            [0.0, 0.5, 0.0],
            [1.0, 0.5, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 1.0, 0.0],
        ], requires_grad=True)
        dist = constraint._boundary_distance(bc_coords)
        assert dist.abs().max().item() < 1e-6
