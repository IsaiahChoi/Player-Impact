"""Betting-market mispricing detection.

Compares model-implied game distributions (from Monte Carlo simulation) against
market closing lines and flags games where the discrepancy exceeds calibrated
thresholds.

Workflow
--------
1. The Bayesian simulator produces a spread distribution, total distribution,
   and win probability for every game.
2. The market loader provides closing spreads, totals, and moneylines.
3. This module merges the two, computes edge metrics, and assigns a
   ``confidence`` score based on posterior width.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.market_comparison.implied_distributions import moneyline_to_prob

logger = logging.getLogger(__name__)


def detect_mispricings(
    model_outputs: pd.DataFrame,
    market_lines: pd.DataFrame,
    threshold_spread: float = 1.5,
    threshold_total: float = 2.0,
    threshold_prob: float = 0.04,
) -> pd.DataFrame:
    """Flag games where model and market disagree beyond threshold values.

    Args:
        model_outputs: One row per game with columns:

            ``game_id, home_team, away_team,
            model_spread_mean, model_spread_std,
            model_total_mean,  model_total_std,
            model_home_win_prob``.

            Produced by iterating :meth:`~src.simulation.game_simulator.BayesianGameSimulator.simulate_game`
            over a set of games and collecting the summary statistics.

        market_lines: One row per game with columns:

            ``game_id, home_team, away_team,
            home_spread, total,
            home_moneyline, away_moneyline``.

        threshold_spread: Absolute edge (model − market spread, in points)
            above which the game is flagged.  Default 1.5.
        threshold_total: Absolute edge (model − market total, in points).
            Default 2.0.
        threshold_prob: Absolute win-probability edge (model − market).
            Default 0.04 (4 percentage points).

    Returns:
        ``DataFrame`` with one row per game that appears in both inputs,
        sorted by ``|spread_edge|`` descending.  Columns:

        ``game_id, home_team, away_team,
        model_spread, market_spread, spread_edge,
        model_total, market_total, total_edge,
        model_home_win_prob, market_home_win_prob, prob_edge,
        is_mispriced, confidence``.

    Notes:
        The ``confidence`` metric is inversely related to the model's
        posterior uncertainty (spread_std and total_std).  Lower uncertainty
        → higher confidence.  It is scaled to [0, 1] within the returned
        DataFrame using a min-max normalisation.
    """
    required_model = {
        "game_id", "home_team", "away_team",
        "model_spread_mean", "model_total_mean", "model_home_win_prob",
    }
    required_market = {
        "game_id", "home_team", "away_team",
        "home_spread", "total",
    }
    _check_columns(model_outputs, required_model, "model_outputs")
    _check_columns(market_lines, required_market, "market_lines")

    # ------------------------------------------------------------------
    # Merge on game_id
    # ------------------------------------------------------------------
    merged = model_outputs.merge(
        market_lines,
        on="game_id",
        suffixes=("_model", "_market"),
        how="inner",
    )

    if len(merged) == 0:
        logger.warning("No games matched between model_outputs and market_lines.")
        return pd.DataFrame(
            columns=[
                "game_id", "home_team", "away_team",
                "model_spread", "market_spread", "spread_edge",
                "model_total", "market_total", "total_edge",
                "model_home_win_prob", "market_home_win_prob", "prob_edge",
                "is_mispriced", "confidence",
            ]
        )

    # Resolve home_team / away_team from model side (prefer _model suffix if present)
    for side in ["home_team", "away_team"]:
        if side + "_model" in merged.columns:
            merged[side] = merged[side + "_model"]
        elif side + "_market" in merged.columns:
            merged[side] = merged[side + "_market"]

    # ------------------------------------------------------------------
    # Edge computation
    # ------------------------------------------------------------------
    # Spread edge: model_spread_mean vs market home_spread.
    # Note: both should use the same sign convention (negative = home favoured).
    merged["spread_edge"] = merged["model_spread_mean"] - merged["home_spread"]
    merged["total_edge"] = merged["model_total_mean"] - merged["total"]

    # Market win probability from moneyline (if available)
    merged["market_home_win_prob"] = merged.apply(
        _extract_market_home_prob, axis=1
    )
    merged["prob_edge"] = merged["model_home_win_prob"] - merged["market_home_win_prob"]

    # ------------------------------------------------------------------
    # Mispricing flag
    # ------------------------------------------------------------------
    merged["is_mispriced"] = (
        (merged["spread_edge"].abs() > threshold_spread)
        | (merged["total_edge"].abs() > threshold_total)
        | (merged["prob_edge"].abs() > threshold_prob)
    )

    # ------------------------------------------------------------------
    # Confidence score (inversely related to posterior uncertainty)
    # ------------------------------------------------------------------
    spread_std_col = "model_spread_std" if "model_spread_std" in merged.columns else None
    total_std_col = "model_total_std" if "model_total_std" in merged.columns else None

    if spread_std_col and total_std_col:
        raw_uncertainty = merged[spread_std_col] + merged[total_std_col]
    elif spread_std_col:
        raw_uncertainty = merged[spread_std_col]
    elif total_std_col:
        raw_uncertainty = merged[total_std_col]
    else:
        raw_uncertainty = pd.Series(np.ones(len(merged)), index=merged.index)

    # Confidence = 1 − min-max normalised uncertainty
    u_min = raw_uncertainty.min()
    u_max = raw_uncertainty.max()
    if u_max > u_min:
        normalised = (raw_uncertainty - u_min) / (u_max - u_min)
    else:
        normalised = pd.Series(np.zeros(len(merged)), index=merged.index)
    merged["confidence"] = (1.0 - normalised).round(4)

    # ------------------------------------------------------------------
    # Final column selection and sort
    # ------------------------------------------------------------------
    out = merged.rename(
        columns={
            "model_spread_mean": "model_spread",
            "home_spread": "market_spread",
            "model_total_mean": "model_total",
            "total": "market_total",
        }
    )

    output_cols = [
        "game_id", "home_team", "away_team",
        "model_spread", "market_spread", "spread_edge",
        "model_total", "market_total", "total_edge",
        "model_home_win_prob", "market_home_win_prob", "prob_edge",
        "is_mispriced", "confidence",
    ]
    for col in output_cols:
        if col not in out.columns:
            out[col] = np.nan

    out = out[output_cols].sort_values("spread_edge", key=abs, ascending=False).reset_index(drop=True)

    n_mispriced = int(out["is_mispriced"].sum())
    logger.info(
        "Mispricing detection complete: %d / %d games flagged.",
        n_mispriced, len(out),
    )
    return out


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _check_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    """Raise ``ValueError`` if any required column is missing.

    Args:
        df: ``DataFrame`` to check.
        required: Set of required column names.
        name: Descriptive name for the DataFrame (used in error message).
    """
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"'{name}' is missing required columns: {sorted(missing)}")


def _extract_market_home_prob(row: pd.Series) -> float:
    """Attempt to extract the market home win probability.

    Tries ``home_moneyline`` first, then falls back to ``away_moneyline``
    (inverted), then to a spread-based probit estimate.

    Args:
        row: A row from the merged ``DataFrame``.

    Returns:
        Implied home win probability in [0, 1].
    """
    from scipy.stats import norm

    # Try moneyline columns
    home_ml_col = next(
        (c for c in ["home_moneyline", "home_moneyline_market", "home_moneyline_model"]
         if c in row.index and not pd.isna(row[c])), None
    )
    away_ml_col = next(
        (c for c in ["away_moneyline", "away_moneyline_market", "away_moneyline_model"]
         if c in row.index and not pd.isna(row[c])), None
    )

    if home_ml_col and away_ml_col:
        try:
            ph = moneyline_to_prob(int(row[home_ml_col]))
            pa = moneyline_to_prob(int(row[away_ml_col]))
            total_raw = ph + pa
            return round(ph / total_raw, 4) if total_raw > 0 else 0.5
        except Exception:  # noqa: BLE001
            pass

    if home_ml_col:
        try:
            return moneyline_to_prob(int(row[home_ml_col]))
        except Exception:  # noqa: BLE001
            pass

    # Fallback: probit from spread
    spread_col = next(
        (c for c in ["market_spread", "home_spread"] if c in row.index and not pd.isna(row.get(c, np.nan))),
        None,
    )
    if spread_col:
        spread_val = float(row[spread_col])
        return float(norm.cdf(-spread_val / 13.5))

    return 0.5
