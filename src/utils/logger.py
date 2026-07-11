"""Experiment logging utilities for APEX-PINN.

Provides a thin wrapper around Python's logging module and optional
TensorBoard ``SummaryWriter``.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

_LOGGER_NAME = "apex_pinn"


def setup_logger(
    log_dir: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure and return the project-wide logger.

    Parameters
    ----------
    log_dir : str or Path, optional
        If provided, a ``FileHandler`` is added that writes to
        ``<log_dir>/experiment.log``.
    level : int
        Logging level (default ``INFO``).

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """
    logger = logging.getLogger(_LOGGER_NAME)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(level)
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # File handler
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / "experiment.log")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def get_logger() -> logging.Logger:
    """Return the project-wide logger (must call ``setup_logger`` first)."""
    return logging.getLogger(_LOGGER_NAME)


class TBWriter:
    """Thin, optional wrapper around TensorBoard ``SummaryWriter``.

    If *log_dir* is ``None`` all write calls become no-ops, so code can
    call the writer unconditionally without guarding for ``None``.

    Parameters
    ----------
    log_dir : str or Path, optional
        TensorBoard log directory.  ``None`` disables logging.
    """

    def __init__(self, log_dir: str | Path | None = None) -> None:
        self._writer = None
        if log_dir is not None:
            from torch.utils.tensorboard import SummaryWriter

            self._writer = SummaryWriter(log_dir=str(log_dir))

    # -- Scalar / dict logging --------------------------------------------

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        """Log a single scalar value."""
        if self._writer is not None:
            self._writer.add_scalar(tag, value, step)

    def add_scalars(
        self,
        main_tag: str,
        tag_scalar_dict: Dict[str, float],
        step: int,
    ) -> None:
        """Log multiple scalars under one main tag."""
        if self._writer is not None:
            self._writer.add_scalars(main_tag, tag_scalar_dict, step)

    def add_figure(self, tag: str, figure: Any, step: int) -> None:
        """Log a Matplotlib figure."""
        if self._writer is not None:
            self._writer.add_figure(tag, figure, step)

    def add_hparams(
        self,
        hparam_dict: Dict[str, Any],
        metric_dict: Dict[str, float],
    ) -> None:
        """Log hyper-parameters and associated metrics."""
        if self._writer is not None:
            self._writer.add_hparams(hparam_dict, metric_dict)

    def flush(self) -> None:
        """Flush pending events to disk."""
        if self._writer is not None:
            self._writer.flush()

    def close(self) -> None:
        """Close the underlying writer."""
        if self._writer is not None:
            self._writer.close()
