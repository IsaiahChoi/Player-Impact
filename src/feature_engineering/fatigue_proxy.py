"""Fatigue and workload proxy features for NFL players.

Augments the per-player-game ``DataFrame`` (produced by
:func:`~src.feature_engineering.player_features.build_player_game_features`)
with four new columns that capture cumulative load, recent rest, and
late-season dynamics:

* ``season_snap_cumulative`` — running total of snaps within the season.
* ``rest_days`` — estimated days of rest before the game.
* ``late_season`` — boolean flag for week ≥ 14.
* ``back_to_back_heavy`` — boolean flag if prior-game snaps exceed the
  player's career 90th-percentile snap count.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# NFL regular season starts with roughly 7 days between games.
# Bye weeks give 14 days; this proxy uses a simple rule:
# if the week gap > 1, assume a bye week (14 days); otherwise 7 days.
_NORMAL_REST_DAYS: int = 7
_BYE_REST_DAYS: int = 14
_LATE_SEASON_WEEK: int = 14


def build_fatigue_features(player_features: pd.DataFrame) -> pd.DataFrame:
    """Augment player-game features with fatigue and workload proxies.

    The function expects ``player_features`` to contain at minimum:
    ``player_id``, ``game_id``, ``season``, ``week``, ``snap_count``.

    Computation:

    1. Sort each player's games chronologically within a season.
    2. ``season_snap_cumulative``: cumsum of ``snap_count`` within each
       ``(player_id, season)`` group.
    3. ``rest_days``: 14 days after a gap of > 1 week (bye), else 7 days.
       First game of the season defaults to 14 (off-season rest).
    4. ``late_season``: ``week >= 14``.
    5. ``back_to_back_heavy``: ``snap_count`` in the *previous* game exceeds
       the player's 90th-percentile snap count across all games in the data.

    Args:
        player_features: Per-player-game ``DataFrame`` as returned by
            :func:`~src.feature_engineering.player_features.build_player_game_features`.

    Returns:
        A copy of ``player_features`` with four additional columns:
        ``season_snap_cumulative``, ``rest_days``, ``late_season``,
        ``back_to_back_heavy``.

    Raises:
        ValueError: If required columns are absent.
    """
    required = {"player_id", "game_id", "season", "week", "snap_count"}
    missing = required - set(player_features.columns)
    if missing:
        raise ValueError(
            f"player_features is missing required columns for fatigue computation: {missing}"
        )

    df = player_features.copy()
    df = df.sort_values(["player_id", "season", "week", "game_id"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 1. Cumulative snaps within season
    # ------------------------------------------------------------------
    df["season_snap_cumulative"] = (
        df.groupby(["player_id", "season"])["snap_count"]
        .cumsum()
        .astype(float)
    )

    # ------------------------------------------------------------------
    # 2. Rest days proxy
    # ------------------------------------------------------------------
    df["_prev_week"] = df.groupby(["player_id", "season"])["week"].shift(1)
    df["_week_gap"] = df["week"] - df["_prev_week"]

    def _compute_rest(row: pd.Series) -> int:
        gap = row["_week_gap"]
        if pd.isna(gap):
            # First game of the season — full off-season rest
            return _BYE_REST_DAYS
        if gap > 1:
            # Gap > 1 week implies a bye
            return _BYE_REST_DAYS
        return _NORMAL_REST_DAYS

    df["rest_days"] = df.apply(_compute_rest, axis=1)
    df.drop(columns=["_prev_week", "_week_gap"], inplace=True)

    # ------------------------------------------------------------------
    # 3. Late-season flag
    # ------------------------------------------------------------------
    df["late_season"] = df["week"] >= _LATE_SEASON_WEEK

    # ------------------------------------------------------------------
    # 4. Back-to-back heavy flag
    # ------------------------------------------------------------------
    # Per-player 90th percentile snap count (computed once across all games)
    snap_p90 = (
        df.groupby("player_id")["snap_count"]
        .quantile(0.90)
        .rename("snap_p90")
        .reset_index()
    )
    df = df.merge(snap_p90, on="player_id", how="left")

    # Previous game's snap count for each player within a season
    df["_prev_snap"] = df.groupby(["player_id", "season"])["snap_count"].shift(1)

    df["back_to_back_heavy"] = (df["_prev_snap"] > df["snap_p90"]).fillna(False)
    df.drop(columns=["snap_p90", "_prev_snap"], inplace=True)

    logger.info("Fatigue features computed for %d player-game rows.", len(df))
    return df
