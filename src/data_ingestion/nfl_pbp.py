"""NFL play-by-play data ingestion via ``nfl_data_py``.

Fetches raw PBP data for one or more seasons, filters to pass/run plays,
and selects the columns needed downstream by the feature-engineering pipeline.
"""

from __future__ import annotations

import argparse
import logging
from typing import Final

import nfl_data_py as nfl
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column selection
# ---------------------------------------------------------------------------

_KEEP_COLUMNS: Final[list[str]] = [
    "play_id",
    "game_id",
    "season",
    "week",
    "posteam",
    "defteam",
    "home_team",
    "away_team",
    "down",
    "ydstogo",
    "yardline_100",
    "ep",
    "epa",
    "wp",
    "wpa",
    "play_type",
    "touchdown",
    "field_goal_result",
    "posteam_score",
    "defteam_score",
    "passer_player_id",
    "passer_player_name",
    "rusher_player_id",
    "rusher_player_name",
    "receiver_player_id",
    "receiver_player_name",
    "air_yards",
    "yards_after_catch",
    "yards_gained",
    "pass_attempt",
    "rush_attempt",
    "complete_pass",
    "interception",
    "fumble_lost",
    "sack",
    "qb_hit",
]

_PLAY_TYPES: Final[set[str]] = {"pass", "run"}


def load_pbp(seasons: list[int]) -> pd.DataFrame:
    """Load and clean NFL play-by-play data for the requested seasons.

    Uses ``nfl_data_py.import_pbp_data`` to fetch raw PBP data, then:

    * Restricts to the columns enumerated in ``_KEEP_COLUMNS`` (skipping any
      that are absent in the raw data to handle API changes gracefully).
    * Filters to ``play_type in {"pass", "run"}`` — excludes punts, kickoffs,
      field-goal-only plays, and penalty-only rows.
    * Sorts by ``(game_id, play_id)``.

    Args:
        seasons: List of NFL seasons (years) to fetch, e.g. ``[2022, 2023]``.

    Returns:
        Cleaned ``DataFrame`` indexed 0…N-1 with one row per play.

    Example:
        >>> pbp = load_pbp([2023])
        >>> pbp.shape[0] > 30_000
        True
    """
    logger.info("Fetching play-by-play data for seasons: %s", seasons)
    raw: pd.DataFrame = nfl.import_pbp_data(seasons)
    logger.info("Raw PBP rows fetched: %d", len(raw))

    # Select only columns that exist in the raw DataFrame
    available = [c for c in _KEEP_COLUMNS if c in raw.columns]
    missing = set(_KEEP_COLUMNS) - set(available)
    if missing:
        logger.warning("Columns not present in raw PBP (skipped): %s", sorted(missing))

    pbp = raw[available].copy()

    # Filter to pass and run plays
    if "play_type" in pbp.columns:
        pbp = pbp[pbp["play_type"].isin(_PLAY_TYPES)].copy()
    else:
        logger.warning("'play_type' column absent — skipping play-type filter.")

    pbp = pbp.sort_values(["game_id", "play_id"]).reset_index(drop=True)
    logger.info("Cleaned PBP rows (pass/run only): %d", len(pbp))
    return pbp


# ---------------------------------------------------------------------------
# CLI entry point (used by setup.py entry_points)
# ---------------------------------------------------------------------------


def _cli_ingest() -> None:  # pragma: no cover
    """Command-line helper: ``bpim-ingest --seasons 2023 --out data/raw/pbp_2023.parquet``."""
    parser = argparse.ArgumentParser(
        description="Ingest NFL play-by-play and save to Parquet."
    )
    parser.add_argument(
        "--seasons",
        nargs="+",
        type=int,
        default=[2023],
        help="One or more NFL season years (e.g. 2022 2023).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/raw/pbp.parquet",
        help="Output Parquet file path.",
    )
    args = parser.parse_args()
    df = load_pbp(args.seasons)
    import pathlib

    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"Saved {len(df):,} rows → {args.out}")
