"""Tests for training infrastructure: loss functions, sampling, callbacks."""

import pytest
import torch
import torch.nn as nn

from src.training.loss_functions import MultiTaskLoss
from src.training.adaptive_sampling import AdaptiveCollocationSampler


class TestMultiTaskLoss:
    def test_learnable_weights(self):
        loss_fn = MultiTaskLoss(
            task_names=["a", "b", "c"],
            initial_weights={"a": 1.0, "b": 2.0, "c": 0.5},
            learnable=True,
        )
        losses = {
            "a": torch.tensor(0.1),
            "b": torch.tensor(0.2),
            "c": torch.tensor(0.3),
        }
        result = loss_fn(losses)
        assert "total" in result
        assert result["total"].requires_grad

    def test_fixed_weights(self):
        loss_fn = MultiTaskLoss(
            task_names=["x", "y"],
            initial_weights={"x": 2.0, "y": 3.0},
            learnable=False,
        )
        losses = {
            "x": torch.tensor(1.0),
            "y": torch.tensor(1.0),
        }
        result = loss_fn(losses)
        # Total should be 2*1 + 3*1 = 5
        assert abs(result["total"].item() - 5.0) < 1e-5

    def test_missing_tasks_handled(self):
        loss_fn = MultiTaskLoss(
            task_names=["a", "b", "c"],
            learnable=False,
        )
        # Only provide a subset
        losses = {"a": torch.tensor(1.0)}
        result = loss_fn(losses)
        assert "total" in result


class TestAdaptiveCollocationSampler:
    @pytest.fixture
    def sampler(self):
        return AdaptiveCollocationSampler(
            domain={"x": [0.0, 1.0], "y": [0.0, 1.0]},
            t_range=(0.0, 1.0),
        )

    def test_uniform_sampling(self, sampler):
        pts = sampler.sample_interior(n=100, epoch=0)
        assert pts.shape == (100, 3)
        assert pts.requires_grad

    def test_boundary_sampling(self, sampler):
        pts = sampler.sample_boundary(n_per_side=50)
        assert pts.shape[0] == 200  # 4 sides × 50
        assert pts.shape[1] == 3

    def test_initial_sampling(self, sampler):
        pts = sampler.sample_initial(n=50)
        assert pts.shape == (50, 3)
        # All t values should be 0
        assert torch.allclose(pts[:, 2], torch.zeros(50))

    def test_residual_update_and_sample(self, sampler):
        pts = sampler.sample_interior(n=100, epoch=0)
        residuals = torch.rand(100)
        sampler.update_residuals(pts[:, :3].detach(), residuals)
        # Now sample with residual weighting
        pts_weighted = sampler.sample_interior(n=50, epoch=3000)
        assert pts_weighted.shape[1] == 3

    def test_points_in_domain(self, sampler):
        pts = sampler.sample_interior(n=1000, epoch=0)
        assert pts[:, 0].min() >= 0.0
        assert pts[:, 0].max() <= 1.0
        assert pts[:, 1].min() >= 0.0
        assert pts[:, 1].max() <= 1.0
