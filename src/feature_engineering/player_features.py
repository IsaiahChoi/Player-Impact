"""Per-player, per-game feature aggregation from NFL play-by-play data.

Builds a long-format ``DataFrame`` where each row represents a single player's
contributions in a single game.  Columns vary by position group but all share
a common schema including a ``snap_count`` proxy and per-play EPA metrics.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_player_game_features(pbp: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-player, per-game statistics from play-by-play data.

    For each ``(player_id, game_id)`` combination the function computes
    position-specific statistics:

    * **QBs** (identified via ``passer_player_id``): pass attempts, completions,
      passing yards, passing TDs, interceptions, sacks taken, EPA per dropback.
    * **RBs** (``rusher_player_id``): rush attempts, rushing yards, rush TDs,
      EPA per rush.
    * **WRs/TEs** (``receiver_player_id``): targets, receptions, receiving yards,
      receiving TDs, average air yards, average yards after catch, EPA per target.

    A ``snap_count`` proxy is computed as the number of distinct plays in which
    the player appears as passer, rusher, or receiver.

    Args:
        pbp: Cleaned play-by-play ``DataFrame`` as returned by
             :func:`~src.data_ingestion.nfl_pbp.load_pbp`.

    Returns:
        Long-format ``DataFrame`` with columns:

        ``player_id, player_name, game_id, season, week, team,
        position_group, snap_count, pass_attempts, completions,
        passing_yards, passing_tds, interceptions, sacks_taken,
        epa_per_dropback, rush_attempts, rushing_yards, rush_tds,
        epa_per_rush, targets, receptions, receiving_yards,
        receiving_tds, avg_air_yards, avg_yac, epa_per_target``.

    Raises:
        ValueError: If required base columns are absent from ``pbp``.
    """
    required_base = {"game_id", "play_id", "posteam"}
    missing = required_base - set(pbp.columns)
    if missing:
        raise ValueError(f"PBP DataFrame missing required columns: {missing}")

    frames: list[pd.DataFrame] = []

    # ------------------------------------------------------------------
    # QB features — based on passer_player_id
    # ------------------------------------------------------------------
    if "passer_player_id" in pbp.columns:
        pass_plays = pbp.dropna(subset=["passer_player_id"]).copy()
        qb = (
            pass_plays.groupby(["passer_player_id", "passer_player_name", "game_id"])
            .apply(_agg_qb, include_groups=False)
            .reset_index()
        )
        qb = qb.rename(
            columns={
                "passer_player_id": "player_id",
                "passer_player_name": "player_name",
            }
        )
        # Attach game metadata (season, week, team)
        meta = (
            pass_plays[["game_id", "season", "week", "posteam", "passer_player_id"]]
            .drop_duplicates(subset=["game_id", "passer_player_id"])
            .rename(columns={"passer_player_id": "player_id", "posteam": "team"})
        )
        qb = qb.merge(meta, on=["player_id", "game_id"], how="left")
        qb["position_group"] = "QB"
        frames.append(qb)

    # ------------------------------------------------------------------
    # RB features — based on rusher_player_id
    # ------------------------------------------------------------------
    if "rusher_player_id" in pbp.columns:
        run_plays = pbp.dropna(subset=["rusher_player_id"]).copy()
        rb = (
            run_plays.groupby(["rusher_player_id", "rusher_player_name", "game_id"])
            .apply(_agg_rb, include_groups=False)
            .reset_index()
        )
        rb = rb.rename(
            columns={
                "rusher_player_id": "player_id",
                "rusher_player_name": "player_name",
            }
        )
        meta = (
            run_plays[["game_id", "season", "week", "posteam", "rusher_player_id"]]
            .drop_duplicates(subset=["game_id", "rusher_player_id"])
            .rename(columns={"rusher_player_id": "player_id", "posteam": "team"})
        )
        rb = rb.merge(meta, on=["player_id", "game_id"], how="left")
        rb["position_group"] = "RB"
        frames.append(rb)

    # ------------------------------------------------------------------
    # WR/TE features — based on receiver_player_id
    # ------------------------------------------------------------------
    if "receiver_player_id" in pbp.columns:
        rec_plays = pbp.dropna(subset=["receiver_player_id"]).copy()
        wr = (
            rec_plays.groupby(["receiver_player_id", "receiver_player_name", "game_id"])
            .apply(_agg_receiver, include_groups=False)
            .reset_index()
        )
        wr = wr.rename(
            columns={
                "receiver_player_id": "player_id",
                "receiver_player_name": "player_name",
            }
        )
        meta = (
            rec_plays[["game_id", "season", "week", "posteam", "receiver_player_id"]]
            .drop_duplicates(subset=["game_id", "receiver_player_id"])
            .rename(columns={"receiver_player_id": "player_id", "posteam": "team"})
        )
        wr = wr.merge(meta, on=["player_id", "game_id"], how="left")
        wr["position_group"] = "WR"
        frames.append(wr)

    if not frames:
        logger.warning("No player features could be built — check PBP columns.")
        return pd.DataFrame()

    player_df = pd.concat(frames, ignore_index=True, sort=False)

    # ------------------------------------------------------------------
    # Snap-count proxy: plays per (player_id, game_id) across all roles
    # ------------------------------------------------------------------
    snap_rows: list[pd.DataFrame] = []
    for id_col in ["passer_player_id", "rusher_player_id", "receiver_player_id"]:
        if id_col in pbp.columns:
            tmp = pbp[["game_id", "play_id", id_col]].dropna(subset=[id_col])
            tmp = tmp.rename(columns={id_col: "player_id"})
            snap_rows.append(tmp)

    if snap_rows:
        snaps = pd.concat(snap_rows, ignore_index=True)
        snaps = (
            snaps.drop_duplicates(subset=["game_id", "play_id", "player_id"])
            .groupby(["player_id", "game_id"])
            .size()
            .reset_index(name="snap_count")
        )
        player_df = player_df.merge(snaps, on=["player_id", "game_id"], how="left")
    else:
        player_df["snap_count"] = np.nan

    player_df["snap_count"] = player_df["snap_count"].fillna(0).astype(int)

    # Ensure a consistent column order
    canonical_cols = [
        "player_id", "player_name", "game_id", "season", "week", "team",
        "position_group", "snap_count",
        "pass_attempts", "completions", "passing_yards", "passing_tds",
        "interceptions", "sacks_taken", "epa_per_dropback",
        "rush_attempts", "rushing_yards", "rush_tds", "epa_per_rush",
        "targets", "receptions", "receiving_yards", "receiving_tds",
        "avg_air_yards", "avg_yac", "epa_per_target",
    ]
    for col in canonical_cols:
        if col not in player_df.columns:
            player_df[col] = np.nan

    player_df = player_df[canonical_cols].reset_index(drop=True)
    logger.info("Player-game features built: %d rows, %d unique players", len(player_df), player_df["player_id"].nunique())
    return player_df


# ---------------------------------------------------------------------------
# Private aggregation helpers
# ---------------------------------------------------------------------------


def _agg_qb(grp: pd.DataFrame) -> pd.Series:
    """Aggregate QB statistics for a single (passer, game) group."""
    pass_att = int(grp.get("pass_attempt", pd.Series(dtype=float)).sum())
    completions = int(grp.get("complete_pass", pd.Series(dtype=float)).sum())
    passing_yards = float(
        grp.loc[grp.get("pass_attempt", pd.Series(0)) == 1, "yards_gained"].sum()
        if "yards_gained" in grp.columns else 0
    )
    passing_tds = int(
        grp.loc[grp.get("pass_attempt", pd.Series(0)) == 1, "touchdown"].sum()
        if "touchdown" in grp.columns else 0
    )
    interceptions = int(grp.get("interception", pd.Series(dtype=float)).sum())
    sacks_taken = int(grp.get("sack", pd.Series(dtype=float)).sum())
    epa_vals = grp["epa"].dropna() if "epa" in grp.columns else pd.Series(dtype=float)
    epa_per_dropback = float(epa_vals.mean()) if len(epa_vals) > 0 else np.nan

    return pd.Series(
        {
            "pass_attempts": pass_att,
            "completions": completions,
            "passing_yards": passing_yards,
            "passing_tds": passing_tds,
            "interceptions": interceptions,
            "sacks_taken": sacks_taken,
            "epa_per_dropback": epa_per_dropback,
        }
    )


def _agg_rb(grp: pd.DataFrame) -> pd.Series:
    """Aggregate RB statistics for a single (rusher, game) group."""
    rush_att = int(grp.get("rush_attempt", pd.Series(dtype=float)).sum())
    rushing_yards = float(grp["yards_gained"].sum() if "yards_gained" in grp.columns else 0)
    rush_tds = int(grp["touchdown"].sum() if "touchdown" in grp.columns else 0)
    epa_vals = grp["epa"].dropna() if "epa" in grp.columns else pd.Series(dtype=float)
    epa_per_rush = float(epa_vals.mean()) if len(epa_vals) > 0 else np.nan

    return pd.Series(
        {
            "rush_attempts": rush_att,
            "rushing_yards": rushing_yards,
            "rush_tds": rush_tds,
            "epa_per_rush": epa_per_rush,
        }
    )


def _agg_receiver(grp: pd.DataFrame) -> pd.Series:
    """Aggregate WR/TE statistics for a single (receiver, game) group."""
    targets = len(grp)
    receptions = int(grp.get("complete_pass", pd.Series(dtype=float)).sum())
    receiving_yards = float(grp["yards_gained"].sum() if "yards_gained" in grp.columns else 0)
    receiving_tds = int(grp["touchdown"].sum() if "touchdown" in grp.columns else 0)
    avg_air_yards = float(grp["air_yards"].mean()) if "air_yards" in grp.columns else np.nan
    avg_yac = float(grp["yards_after_catch"].mean()) if "yards_after_catch" in grp.columns else np.nan
    epa_vals = grp["epa"].dropna() if "epa" in grp.columns else pd.Series(dtype=float)
    epa_per_target = float(epa_vals.mean()) if len(epa_vals) > 0 else np.nan

    return pd.Series(
        {
            "targets": targets,
            "receptions": receptions,
            "receiving_yards": receiving_yards,
            "receiving_tds": receiving_tds,
            "avg_air_yards": avg_air_yards,
            "avg_yac": avg_yac,
            "epa_per_target": epa_per_target,
        }
    )
