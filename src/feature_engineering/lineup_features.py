"""Lineup-level feature construction.

Groups players into "primary lineups" for each (game, team) pair and
computes lineup-level EPA and experience metrics.
"""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_lineup_features(
    pbp: pd.DataFrame,
    player_features: pd.DataFrame,
) -> pd.DataFrame:
    """Build lineup-level features for each (game_id, team) combination.

    A *primary lineup* is defined as the set of players who appear in more
    than 50 % of that team's offensive plays in a given game.  This is a
    practical approximation: the true starting 11 requires participation
    data, which may not always be available.

    For each lineup the function computes:

    * ``lineup_id`` — SHA-256 hash of the sorted player-ID tuple (stable,
      human-readable 16-char prefix).
    * ``player_ids`` — sorted list of player IDs in the primary lineup.
    * ``lineup_experience`` — number of prior games in the dataset where the
      *exact same* ``lineup_id`` appeared (provides a measure of cohesion).
    * ``total_epa`` — sum of each lineup member's mean EPA per play across the
      game.
    * ``avg_epa_per_play`` — ``total_epa`` divided by the number of lineup
      members.

    Args:
        pbp: Cleaned play-by-play ``DataFrame`` (from
             :func:`~src.data_ingestion.nfl_pbp.load_pbp`).
        player_features: Per-player-game features (from
             :func:`~src.feature_engineering.player_features.build_player_game_features`).

    Returns:
        ``DataFrame`` with columns:
        ``[game_id, team, lineup_id, player_ids, n_lineup_players,
        lineup_experience, total_epa, avg_epa_per_play]``.
    """
    required_pbp = {"game_id", "posteam", "play_id"}
    missing = required_pbp - set(pbp.columns)
    if missing:
        raise ValueError(f"PBP is missing columns: {missing}")

    # ------------------------------------------------------------------
    # Step 1: Identify primary lineup per (game_id, posteam)
    # ------------------------------------------------------------------
    records = _extract_primary_lineups(pbp)

    if not records:
        logger.warning("No lineup records could be extracted.")
        return pd.DataFrame(
            columns=[
                "game_id", "team", "lineup_id", "player_ids",
                "n_lineup_players", "lineup_experience", "total_epa", "avg_epa_per_play",
            ]
        )

    lineup_df = pd.DataFrame(records)

    # ------------------------------------------------------------------
    # Step 2: Compute lineup experience (prior appearances of same lineup_id)
    # ------------------------------------------------------------------
    # Sort by season then week to establish chronological order
    if "season" in pbp.columns and "week" in pbp.columns:
        game_order = (
            pbp[["game_id", "season", "week"]]
            .drop_duplicates("game_id")
            .sort_values(["season", "week"])
        )
        lineup_df = lineup_df.merge(game_order, on="game_id", how="left")
        lineup_df = lineup_df.sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    else:
        lineup_df["season"] = np.nan
        lineup_df["week"] = np.nan

    lineup_df["lineup_experience"] = lineup_df.groupby("lineup_id").cumcount()

    # ------------------------------------------------------------------
    # Step 3: Compute lineup EPA from player-level features
    # ------------------------------------------------------------------
    lineup_df = _attach_lineup_epa(lineup_df, player_features)

    # Select and order output columns
    out_cols = [
        "game_id", "team", "lineup_id", "player_ids",
        "n_lineup_players", "lineup_experience", "total_epa", "avg_epa_per_play",
    ]
    for col in out_cols:
        if col not in lineup_df.columns:
            lineup_df[col] = np.nan

    logger.info("Lineup features built: %d rows", len(lineup_df))
    return lineup_df[out_cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _extract_primary_lineups(pbp: pd.DataFrame) -> list[dict[str, Any]]:
    """Identify the primary lineup for each (game_id, posteam) pair.

    For each offensive team in a game, count how many plays each player
    appears in (as passer, rusher, or receiver).  Players who appear in
    more than 50 % of that team's plays are considered part of the
    primary lineup.

    Args:
        pbp: Play-by-play ``DataFrame``.

    Returns:
        List of dicts suitable for ``pd.DataFrame``.
    """
    # Build long-format: (game_id, posteam, player_id) per play
    player_id_cols = {
        "passer_player_id",
        "rusher_player_id",
        "receiver_player_id",
    }
    present = player_id_cols & set(pbp.columns)

    if not present:
        return []

    parts: list[pd.DataFrame] = []
    for col in present:
        tmp = pbp[["game_id", "posteam", "play_id", col]].dropna(subset=[col]).copy()
        tmp = tmp.rename(columns={col: "player_id"})
        parts.append(tmp)

    long_df = pd.concat(parts, ignore_index=True)
    # Deduplicate: one row per (game_id, posteam, play_id, player_id)
    long_df = long_df.drop_duplicates(subset=["game_id", "posteam", "play_id", "player_id"])

    records: list[dict[str, Any]] = []
    for (game_id, team), grp in long_df.groupby(["game_id", "posteam"]):
        n_plays = grp["play_id"].nunique()
        if n_plays == 0:
            continue
        threshold = n_plays * 0.5
        player_play_counts = Counter(grp["player_id"].tolist())
        primary_players = sorted(
            pid for pid, cnt in player_play_counts.items() if cnt > threshold
        )
        if not primary_players:
            # Fall back to top-5 most common players
            primary_players = sorted(
                pid for pid, _ in player_play_counts.most_common(5)
            )

        lineup_id = _hash_lineup(primary_players)
        records.append(
            {
                "game_id": game_id,
                "team": team,
                "lineup_id": lineup_id,
                "player_ids": primary_players,
                "n_lineup_players": len(primary_players),
            }
        )

    return records


def _hash_lineup(player_ids: list[str]) -> str:
    """Compute a stable 16-char hex hash for a sorted list of player IDs.

    Args:
        player_ids: Sorted list of player ID strings.

    Returns:
        16-character hex string (prefix of SHA-256).
    """
    key = ",".join(player_ids)
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _attach_lineup_epa(
    lineup_df: pd.DataFrame,
    player_features: pd.DataFrame,
) -> pd.DataFrame:
    """Compute lineup-level EPA by aggregating individual player EPA values.

    For each player in the lineup we take the mean EPA per play available
    in ``player_features`` (averaging across position groups if a player
    appears under multiple role columns).

    Args:
        lineup_df: ``DataFrame`` with a ``player_ids`` column (list of IDs)
                   and ``game_id``.
        player_features: Per-player-game ``DataFrame``.

    Returns:
        ``lineup_df`` augmented with ``total_epa`` and ``avg_epa_per_play``.
    """
    # Build a single EPA-per-player-game lookup
    epa_cols = [c for c in ["epa_per_dropback", "epa_per_rush", "epa_per_target"] if c in player_features.columns]

    if not epa_cols:
        lineup_df["total_epa"] = np.nan
        lineup_df["avg_epa_per_play"] = np.nan
        return lineup_df

    # Melt EPA columns and take the first non-NaN value per (player_id, game_id)
    epa_long_frames: list[pd.DataFrame] = []
    for col in epa_cols:
        tmp = player_features[["player_id", "game_id", col]].dropna(subset=[col])
        tmp = tmp.rename(columns={col: "epa"})
        epa_long_frames.append(tmp)

    epa_long = pd.concat(epa_long_frames, ignore_index=True)
    epa_lookup = (
        epa_long.groupby(["player_id", "game_id"])["epa"]
        .mean()
        .reset_index()
    )
    epa_lookup_dict: dict[tuple[str, Any], float] = {
        (row["player_id"], row["game_id"]): row["epa"]
        for _, row in epa_lookup.iterrows()
    }

    total_epas: list[float] = []
    avg_epas: list[float] = []
    for _, row in lineup_df.iterrows():
        epas = [
            epa_lookup_dict.get((pid, row["game_id"]), np.nan)
            for pid in row["player_ids"]
        ]
        valid_epas = [e for e in epas if not np.isnan(e)]
        if valid_epas:
            total_epas.append(float(np.sum(valid_epas)))
            avg_epas.append(float(np.mean(valid_epas)))
        else:
            total_epas.append(np.nan)
            avg_epas.append(np.nan)

    lineup_df = lineup_df.copy()
    lineup_df["total_epa"] = total_epas
    lineup_df["avg_epa_per_play"] = avg_epas
    return lineup_df
