"""Tests for APEX-PINN architectures: MLP, KAN, Transformer.

Verifies that all three backbones:
    1. Accept the correct input shape
    2. Produce the correct output shape
    3. Are differentiable (gradients flow)
    4. Respect the PINNBackbone contract
"""

import pytest
import torch

from src.architectures import build_backbone
from src.architectures.base import PINNBackbone
from src.architectures.mlp import FourierMLP
from src.architectures.kan import BSplineKAN
from src.architectures.transformer import PhysicsTransformer


INPUT_DIM = 6
OUTPUT_DIM = 6
BATCH = 32


@pytest.fixture(params=["mlp", "kan", "transformer"])
def backbone(request):
    """Instantiate each architecture with default settings."""
    return build_backbone(
        request.param,
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
    )


class TestBackboneContract:
    """Verify all architectures satisfy the PINNBackbone contract."""

    def test_is_pinn_backbone(self, backbone):
        assert isinstance(backbone, PINNBackbone)

    def test_output_shape(self, backbone):
        x = torch.randn(BATCH, INPUT_DIM)
        y = backbone(x)
        assert y.shape == (BATCH, OUTPUT_DIM)

    def test_differentiable(self, backbone):
        x = torch.randn(BATCH, INPUT_DIM, requires_grad=True)
        y = backbone(x)
        loss = y.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == (BATCH, INPUT_DIM)

    def test_count_parameters_positive(self, backbone):
        assert backbone.count_parameters() > 0

    def test_summary(self, backbone):
        s = backbone.summary()
        assert "architecture" in s
        assert "trainable_params" in s
        assert s["input_dim"] == INPUT_DIM
        assert s["output_dim"] == OUTPUT_DIM


class TestFourierMLP:
    def test_custom_hidden_dims(self):
        model = FourierMLP(
            input_dim=3, output_dim=2, hidden_dims=[64, 64]
        )
        x = torch.randn(10, 3)
        assert model(x).shape == (10, 2)


class TestBSplineKAN:
    def test_grid_refinement(self):
        model = BSplineKAN(input_dim=3, output_dim=2, grid_size=3)
        x = torch.randn(10, 3)
        y_before = model(x).detach()
        model.refine_grid(10)
        y_after = model(x)
        # Shapes should still be correct after refinement
        assert y_after.shape == (10, 2)


class TestPhysicsTransformer:
    def test_no_params_input(self):
        """Transformer should handle spatial-only input gracefully."""
        model = PhysicsTransformer(
            input_dim=3, output_dim=2, spatial_dim=3
        )
        x = torch.randn(10, 3)
        assert model(x).shape == (10, 2)


class TestBuildBackbone:
    def test_unknown_architecture_raises(self):
        with pytest.raises(ValueError, match="Unknown architecture"):
            build_backbone("nonexistent")
