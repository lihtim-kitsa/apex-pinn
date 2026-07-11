"""Abstract base class for all APEX-PINN backbone architectures.

Every backbone maps a batch of spatio-temporal-parameter coordinates to
a set of *raw* output channels.  The hard-constraint enforcement layer
(see ``src.physics.hard_constraints``) post-processes these raw outputs
into physically admissible fields.
"""

from __future__ import annotations

import abc
from typing import Dict

import torch
import torch.nn as nn


class PINNBackbone(nn.Module, abc.ABC):
    """Contract that every APEX-PINN backbone must fulfil.

    Parameters
    ----------
    input_dim : int
        Number of input features.  For the full coupled MHD problem this
        is 6: ``(x, y, t, Ha, Ra, Rem)``.
    output_dim : int
        Number of raw output channels produced by the network.  The
        hard-constraint layer will derive the physical fields from these.
    """

    def __init__(self, input_dim: int = 6, output_dim: int = 6) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    # -----------------------------------------------------------------
    # Abstract interface
    # -----------------------------------------------------------------

    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw network output.

        Parameters
        ----------
        x : torch.Tensor, shape ``(N, input_dim)``
            Collocation points (coordinates + parameters).

        Returns
        -------
        torch.Tensor, shape ``(N, output_dim)``
            Raw (unconstrained) network output.
        """

    # -----------------------------------------------------------------
    # Convenience helpers
    # -----------------------------------------------------------------

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def summary(self) -> Dict[str, int]:
        """Return a compact summary dictionary."""
        return {
            "architecture": self.__class__.__name__,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "trainable_params": self.count_parameters(),
        }
