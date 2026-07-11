"""Fourier-Feature MLP backbone for APEX-PINN.

Key design choices
------------------
* **Random Fourier Features (RFF)** lift low-dimensional inputs into a
  high-dimensional sinusoidal space, enabling the MLP to capture
  multi-scale dynamics without excessively deep or wide networks.
* **Adaptive activation mixing** blends ``sin`` and ``tanh`` via a
  per-layer learnable gate, giving the optimiser freedom to discover
  the best nonlinearity for each layer.
* **Residual connections** (highway-style) stabilise gradient flow.
"""

from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn

from src.architectures.base import PINNBackbone


class FourierFeatureEmbedding(nn.Module):
    """Map low-dim inputs to Fourier features: ``[sin(Bx), cos(Bx)]``.

    Parameters
    ----------
    input_dim : int
        Dimensionality of the raw input.
    num_frequencies : int
        Number of frequency components (output is ``2 * num_frequencies``).
    sigma : float
        Standard deviation of the frequency matrix ``B``.
    """

    def __init__(
        self,
        input_dim: int,
        num_frequencies: int = 64,
        sigma: float = 1.0,
    ) -> None:
        super().__init__()
        B = torch.randn(input_dim, num_frequencies) * sigma
        self.register_buffer("B", B)

    @property
    def output_dim(self) -> int:
        return 2 * self.B.shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = x @ self.B  # (N, num_freq)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class AdaptiveActivation(nn.Module):
    """Learnable blend of ``sin`` and ``tanh``.

    ``y = gate * sin(x) + (1 - gate) * tanh(x)``

    where *gate* is a per-layer sigmoid-squashed learnable scalar,
    initialised at 0.5 (equal mix).
    """

    def __init__(self) -> None:
        super().__init__()
        self.gate_logit = nn.Parameter(torch.tensor(0.0))  # sigmoid → 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate_logit)
        return gate * torch.sin(x) + (1.0 - gate) * torch.tanh(x)


class FourierMLP(PINNBackbone):
    """Fourier-feature MLP with adaptive activations and skip connections.

    Parameters
    ----------
    input_dim : int
        Number of raw input features (e.g. 6 for the full problem).
    output_dim : int
        Number of raw output channels.
    hidden_dims : list of int
        Width of each hidden layer.
    num_frequencies : int
        Number of Fourier-feature frequencies.
    sigma : float
        Standard deviation for the Fourier frequency matrix.
    """

    def __init__(
        self,
        input_dim: int = 6,
        output_dim: int = 6,
        hidden_dims: Optional[List[int]] = None,
        num_frequencies: int = 64,
        sigma: float = 1.0,
    ) -> None:
        super().__init__(input_dim=input_dim, output_dim=output_dim)

        if hidden_dims is None:
            hidden_dims = [256, 256, 256, 256, 256]

        # Fourier embedding
        self.embedding = FourierFeatureEmbedding(input_dim, num_frequencies, sigma)

        # Build MLP layers
        layers: List[nn.Module] = []
        activations: List[nn.Module] = []
        in_features = self.embedding.output_dim

        for width in hidden_dims:
            layers.append(nn.Linear(in_features, width))
            activations.append(AdaptiveActivation())
            in_features = width

        self.layers = nn.ModuleList(layers)
        self.activations = nn.ModuleList(activations)
        self.output_layer = nn.Linear(in_features, output_dim)

        # Skip-connection projections (if dims mismatch)
        self.skip_projections = nn.ModuleList()
        prev = self.embedding.output_dim
        for width in hidden_dims:
            if prev != width:
                self.skip_projections.append(nn.Linear(prev, width, bias=False))
            else:
                self.skip_projections.append(nn.Identity())
            prev = width

        self._init_weights()

    # -----------------------------------------------------------------

    def _init_weights(self) -> None:
        """Xavier-uniform for hidden layers; small-normal for output."""
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.output_layer.weight, std=1e-3)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embedding(x)
        for linear, act, skip in zip(
            self.layers, self.activations, self.skip_projections
        ):
            residual = skip(h)
            h = act(linear(h)) + residual
        return self.output_layer(h)
