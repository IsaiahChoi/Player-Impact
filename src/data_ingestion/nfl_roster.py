"""NFL roster and participation data ingestion via ``nfl_data_py``.

Provides two functions:

* ``load_rosters`` — season-level player × team mapping with positions.
* ``load_participation`` — play-level player participation (preferred if the
  ``nfl_data_py`` API supports it; otherwise falls back to a PBP-derived
  approximation).
"""

from __future__ import annotations

import logging

import nfl_data_py as nfl
import pandas as pd

logger = logging.getLogger(__name__)

_ROSTER_KEEP: list[str] = [
    "season",
    "team",
    "player_id",
    "player_name",
    "position",
    "status",
]


def load_rosters(seasons: list[int]) -> pd.DataFrame:
    """Load player roster data for the given seasons.

    Uses ``nfl_data_py.import_rosters`` to fetch season-level roster snapshots.
    Selects a standardised subset of columns and drops rows missing a
    ``player_id``.

    Args:
        seasons: NFL season years to include, e.g. ``[2022, 2023]``.

    Returns:
        ``DataFrame`` with columns ``[season, team, player_id, player_name,
        position, status]``, deduplicated on ``(season, player_id)``.
    """
    logger.info("Fetching rosters for seasons: %s", seasons)
    raw: pd.DataFrame = nfl.import_rosters(seasons)
    logger.info("Raw roster rows: %d", len(raw))

    available = [c for c in _ROSTER_KEEP if c in raw.columns]
    missing = set(_ROSTER_KEEP) - set(available)
    if missing:
        logger.warning("Roster columns not found (skipped): %s", sorted(missing))

    df = raw[available].dropna(subset=["player_id"]).copy()
    df = df.drop_duplicates(subset=["season", "player_id"]).reset_index(drop=True)
    logger.info("Roster rows returned: %d", len(df))
    return df


def load_participation(seasons: list[int], pbp: pd.DataFrame | None = None) -> pd.DataFrame:
    """Load or approximate player participation at the play level.

    Preferred path: use ``nfl_data_py.import_participation`` if the function
    is available in the installed version of the library.

    Fallback path: derive approximate participation from play-by-play data.
    For each play the *passer*, *rusher*, and *receiver* are treated as
    offensive participants; no defensive-participation information is available
    without the full participation feed.

    **Limitation (documented)**: The PBP-derived fallback captures only
    skill-position players who touched the ball. Linemen, off-ball linebackers,
    and all defensive players are not represented.  Use the native API data
    wherever possible.

    Args:
        seasons: NFL season years.
        pbp: Pre-loaded PBP ``DataFrame`` (required for the fallback path).
             If ``None`` and the API call fails, an empty ``DataFrame`` is
             returned with a warning.

    Returns:
        ``DataFrame`` with columns
        ``[game_id, play_id, player_id, player_name, side]``
        where ``side ∈ {"offense", "defense"}``.
    """
    # --- Preferred: native API ------------------------------------------
    if hasattr(nfl, "import_participation"):
        try:
            logger.info("Fetching participation data via nfl_data_py API.")
            raw: pd.DataFrame = nfl.import_participation(seasons)
            logger.info("Participation rows fetched: %d", len(raw))

            # Normalise to our schema
            records: list[pd.DataFrame] = []
            # Offensive participants are often stored as a delimited string
            for col, side in [("offense_players", "offense"), ("defense_players", "defense")]:
                if col in raw.columns:
                    exploded = (
                        raw[["game_id", "play_id", col]]
                        .dropna(subset=[col])
                        .assign(**{col: raw[col].str.split(";")})
                        .explode(col)
                        .rename(columns={col: "player_id"})
                        .assign(side=side)
                    )
                    # player_name is not available in participation feed
                    exploded["player_name"] = pd.NA
                    records.append(exploded[["game_id", "play_id", "player_id", "player_name", "side"]])
            if records:
                return pd.concat(records, ignore_index=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("API participation fetch failed (%s); falling back to PBP.", exc)

    # --- Fallback: derive from PBP --------------------------------------
    if pbp is None:
        logger.warning(
            "No PBP data provided for participation fallback — returning empty DataFrame."
        )
        return pd.DataFrame(columns=["game_id", "play_id", "player_id", "player_name", "side"])

    logger.info("Constructing approximate participation from PBP (skill positions only).")

    passer = (
        pbp[["game_id", "play_id", "passer_player_id", "passer_player_name"]]
        .dropna(subset=["passer_player_id"])
        .rename(columns={"passer_player_id": "player_id", "passer_player_name": "player_name"})
        .assign(side="offense")
    )
    rusher = (
        pbp[["game_id", "play_id", "rusher_player_id", "rusher_player_name"]]
        .dropna(subset=["rusher_player_id"])
        .rename(columns={"rusher_player_id": "player_id", "rusher_player_name": "player_name"})
        .assign(side="offense")
    )
    receiver = (
        pbp[["game_id", "play_id", "receiver_player_id", "receiver_player_name"]]
        .dropna(subset=["receiver_player_id"])
        .rename(columns={"receiver_player_id": "player_id", "receiver_player_name": "player_name"})
        .assign(side="offense")
    )

    participation = pd.concat([passer, rusher, receiver], ignore_index=True)
    participation = participation[["game_id", "play_id", "player_id", "player_name", "side"]]
    participation = participation.drop_duplicates().reset_index(drop=True)
    logger.info("Approximate participation rows: %d", len(participation))
    return participation
