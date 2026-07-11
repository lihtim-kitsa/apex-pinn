"""YAML-based configuration loader for APEX-PINN experiments."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

import yaml


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge *override* into *base*, returning a new dict.

    Scalar values in *override* replace those in *base*; nested dicts are
    merged recursively.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class Config:
    """Hierarchical experiment configuration.

    Loads a YAML file and optionally inherits from a base config via the
    ``base`` key.  Supports dot-notation access (``cfg.training.epochs``)
    and dictionary-style access (``cfg["training"]["epochs"]``).

    Parameters
    ----------
    path : str or Path
        Path to the YAML configuration file.
    """

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        with open(path) as f:
            raw: Dict[str, Any] = yaml.safe_load(f) or {}

        # Inherit from base config if specified
        if "base" in raw:
            base_path = path.parent / raw.pop("base")
            base_cfg = Config(base_path)
            self._data = _deep_merge(base_cfg._data, raw)
        else:
            self._data = raw

    # --- Access helpers ---------------------------------------------------

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            return super().__getattribute__(name)
        try:
            value = self._data[name]
        except KeyError:
            raise AttributeError(f"Config has no attribute '{name}'")
        if isinstance(value, dict):
            sub = Config.__new__(Config)
            sub._data = value
            return sub
        return value

    def __getitem__(self, key: str) -> Any:
        return self.__getattr__(key)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def get(self, key: str, default: Any = None) -> Any:
        """Return value for *key* or *default* if missing."""
        try:
            return self.__getattr__(key)
        except AttributeError:
            return default

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain dict copy of the configuration tree."""
        return copy.deepcopy(self._data)

    def __repr__(self) -> str:
        return f"Config({self._data})"
