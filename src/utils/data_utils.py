"""Shared utility functions for the Bayesian Player Impact Model.

Provides config loading, file I/O helpers, probability conversions,
sigmoid, and logging setup.
"""

from __future__ import annotations

import logging
import os
import pathlib
from typing import Any

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def load_config(path: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Load YAML configuration file.

    Args:
        path: Path to YAML config. Defaults to ``config/default.yaml`` relative
              to the repository root (two directories above this file).

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file cannot be located.
    """
    if path is None:
        # Resolve repo root regardless of where Python is invoked from.
        this_dir = pathlib.Path(__file__).resolve().parent
        repo_root = this_dir.parent.parent
        path = repo_root / "config" / "default.yaml"
    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)
    return cfg


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------


def ensure_dir(directory: str | pathlib.Path) -> pathlib.Path:
    """Create directory (and parents) if it does not exist.

    Args:
        directory: Path to create.

    Returns:
        The resolved ``pathlib.Path`` of the directory.
    """
    p = pathlib.Path(directory)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_read_parquet(path: str | pathlib.Path) -> pd.DataFrame | None:
    """Read a Parquet file, returning ``None`` if it does not exist.

    Args:
        path: Path to the Parquet file.

    Returns:
        Loaded ``DataFrame`` or ``None`` if the file is absent.
    """
    p = pathlib.Path(path)
    if not p.exists():
        return None
    return pd.read_parquet(p)


def safe_write_parquet(df: pd.DataFrame, path: str | pathlib.Path) -> None:
    """Write a ``DataFrame`` to Parquet, creating parent directories as needed.

    Args:
        df: DataFrame to persist.
        path: Destination file path.
    """
    p = pathlib.Path(path)
    ensure_dir(p.parent)
    df.to_parquet(p, index=False)


# ---------------------------------------------------------------------------
# Probability / odds conversions
# ---------------------------------------------------------------------------


def prob_to_american(prob: float) -> int:
    """Convert a win probability to American-style moneyline odds.

    Args:
        prob: Win probability in (0, 1).

    Returns:
        American moneyline odds as an integer.
        Favourites (prob > 0.5) are negative; dogs are positive.

    Raises:
        ValueError: If ``prob`` is not strictly between 0 and 1.
    """
    if not (0.0 < prob < 1.0):
        raise ValueError(f"prob must be in (0, 1), got {prob}")
    if prob >= 0.5:
        return int(-round((prob / (1.0 - prob)) * 100))
    else:
        return int(round(((1.0 - prob) / prob) * 100))


def american_to_prob(ml: int) -> float:
    """Convert American moneyline to an implied win probability (no vig removal).

    Args:
        ml: American moneyline (e.g. -110, +130).

    Returns:
        Implied probability in (0, 1).
    """
    if ml < 0:
        return abs(ml) / (abs(ml) + 100.0)
    return 100.0 / (ml + 100.0)


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    """Numerically stable sigmoid function.

    Args:
        x: Input scalar or array.

    Returns:
        ``1 / (1 + exp(-x))``, same shape as input.
    """
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def setup_logging(
    level: str = "INFO",
    fmt: str = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
) -> None:
    """Configure root logger with a sensible default format.

    Args:
        level: Logging level string (e.g. ``"INFO"``, ``"DEBUG"``).
        fmt: Log record format string.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(level=numeric_level, format=fmt, force=True)
