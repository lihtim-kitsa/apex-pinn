"""Training callbacks: logging, checkpointing, and early stopping."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from src.utils.logger import get_logger, TBWriter


class Callback:
    """Base callback with empty hooks."""

    def on_train_start(self, **kw: Any) -> None:
        pass

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any], **kw: Any) -> None:
        pass

    def on_train_end(self, **kw: Any) -> None:
        pass


class ConsoleLogger(Callback):
    """Print training progress to the console every *n* epochs."""

    def __init__(self, every_n: int = 100) -> None:
        self.every_n = every_n
        self.logger = get_logger()
        self._start_time: float = 0.0

    def on_train_start(self, **kw: Any) -> None:
        self._start_time = time.time()
        self.logger.info("Training started.")

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any], **kw: Any) -> None:
        if (epoch + 1) % self.every_n != 0:
            return
        elapsed = time.time() - self._start_time
        total_loss = logs.get("total_loss", float("nan"))
        lr = logs.get("lr", float("nan"))
        self.logger.info(
            f"Epoch {epoch + 1:>6d} | loss={total_loss:.4e} | "
            f"lr={lr:.2e} | time={elapsed:.1f}s"
        )

    def on_train_end(self, **kw: Any) -> None:
        elapsed = time.time() - self._start_time
        self.logger.info(f"Training finished in {elapsed:.1f}s.")


class TensorBoardLogger(Callback):
    """Log scalars to TensorBoard."""

    def __init__(self, writer: TBWriter) -> None:
        self.writer = writer

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any], **kw: Any) -> None:
        for key, value in logs.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(f"train/{key}", value, epoch)
            elif isinstance(value, dict):
                for sub_key, sub_val in value.items():
                    if isinstance(sub_val, (int, float)):
                        self.writer.add_scalar(
                            f"train/{key}/{sub_key}", sub_val, epoch
                        )

    def on_train_end(self, **kw: Any) -> None:
        self.writer.flush()


class Checkpointer(Callback):
    """Save model checkpoints periodically."""

    def __init__(
        self,
        save_dir: str | Path,
        every_n: int = 2000,
        save_best: bool = True,
    ) -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.every_n = every_n
        self.save_best = save_best
        self._best_loss = float("inf")

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any], **kw: Any) -> None:
        model: Optional[nn.Module] = kw.get("model")
        optimizer = kw.get("optimizer")
        if model is None:
            return

        total_loss = logs.get("total_loss", float("inf"))

        # Periodic save
        if (epoch + 1) % self.every_n == 0:
            self._save(model, optimizer, epoch, "periodic")

        # Best model
        if self.save_best and total_loss < self._best_loss:
            self._best_loss = total_loss
            self._save(model, optimizer, epoch, "best")

    def _save(
        self,
        model: nn.Module,
        optimizer: Any,
        epoch: int,
        tag: str,
    ) -> None:
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
        }
        if optimizer is not None:
            state["optimizer_state_dict"] = optimizer.state_dict()
        path = self.save_dir / f"checkpoint_{tag}.pt"
        torch.save(state, path)


class EarlyStopping(Callback):
    """Stop training when loss stagnates.

    Parameters
    ----------
    patience : int
        Epochs to wait without improvement before stopping.
    min_delta : float
        Minimum improvement to count as progress.
    """

    def __init__(self, patience: int = 2000, min_delta: float = 1e-7) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self._best_loss = float("inf")
        self._wait = 0
        self.should_stop = False

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any], **kw: Any) -> None:
        loss = logs.get("total_loss", float("inf"))
        if loss < self._best_loss - self.min_delta:
            self._best_loss = loss
            self._wait = 0
        else:
            self._wait += 1
            if self._wait >= self.patience:
                self.should_stop = True
                get_logger().info(
                    f"Early stopping triggered at epoch {epoch + 1} "
                    f"(no improvement for {self.patience} epochs)."
                )


class MetricsHistory(Callback):
    """Accumulate per-epoch metrics for post-training analysis."""

    def __init__(self) -> None:
        self.history: List[Dict[str, Any]] = []

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any], **kw: Any) -> None:
        entry = {"epoch": epoch}
        for key, value in logs.items():
            if isinstance(value, (int, float)):
                entry[key] = value
        self.history.append(entry)

    def save(self, path: str | Path) -> None:
        """Write history to a JSON file."""
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
