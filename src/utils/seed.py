"""Reproducibility utilities for APEX-PINN experiments."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set all random seeds for full reproducibility.

    Sets seeds for Python's ``random``, NumPy, and PyTorch (CPU + CUDA).
    Also configures CuDNN deterministic mode.

    Parameters
    ----------
    seed : int
        The random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Deterministic CuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """Return the best available device (CUDA > CPU).

    Returns
    -------
    torch.device
        ``cuda`` if a GPU is available, otherwise ``cpu``.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
