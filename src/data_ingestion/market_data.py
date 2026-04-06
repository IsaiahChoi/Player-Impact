"""Betting-market data loader.

Supports two modes:

1. **Real data** — loads from a user-supplied CSV (path set in
   ``config.data.market_lines_csv``).  Expected columns:
   ``game_id, home_team, away_team, home_spread, total,
   home_moneyline, away_moneyline``.

2. **Synthetic data** — generates plausible closing lines from actual
   scoring outcomes in the PBP ``DataFrame`` by adding calibrated noise
   and converting spreads to moneylines via a probit model.

The synthetic lines are *not* intended for real wagering; they serve as a
testing harness so every pipeline stage can be exercised with freely
available data.
"""

from __future__ import annotations

import logging
import pathlib
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.data_utils import prob_to_american

logger = logging.getLogger(__name__)

# Approximate NFL margin-of-victory standard deviation (points)
_NFL_MARGIN_STD: float = 13.5


class MarketDataLoader:
    """Load or synthesise betting-market closing lines.

    Args:
        config: Configuration dictionary (the ``market`` sub-dict or the full
                config; both are handled).

    Attributes:
        csv_path: Path to a real market-lines CSV, or ``None`` if absent.
        spread_noise_std: Gaussian noise σ added to true margin when faking spread.
        total_noise_std: Gaussian noise σ added to true total when faking total.
        margin_std: Probit model σ used to convert spread → win probability.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        # Allow passing the full config or just the 'market' sub-dict
        market_cfg = cfg.get("market", cfg)
        data_cfg = cfg.get("data", cfg)

        csv_path = data_cfg.get("market_lines_csv") or market_cfg.get("market_lines_csv")
        self.csv_path: pathlib.Path | None = (
            pathlib.Path(str(csv_path)) if csv_path else None
        )
        self.spread_noise_std: float = float(
            market_cfg.get("spread_noise_std", 3.0)
        )
        self.total_noise_std: float = float(
            market_cfg.get("total_noise_std", 4.0)
        )
        self.margin_std: float = float(
            market_cfg.get("margin_std", _NFL_MARGIN_STD)
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_closing_lines(
        self,
        seasons: list[int],
        pbp: pd.DataFrame | None = None,
        rng: np.random.Generator | None = None,
    ) -> pd.DataFrame:
        """Return a ``DataFrame`` of closing betting lines for each game.

        Checks for a real CSV first; falls back to synthetic generation from
        ``pbp`` when no CSV is configured or the file does not exist.

        Args:
            seasons: NFL seasons to include (used only when filtering real data).
            pbp: PBP ``DataFrame`` required for synthetic generation.  May be
                 ``None`` when a real CSV is being loaded.
            rng: Optional ``numpy`` random generator for reproducibility.

        Returns:
            ``DataFrame`` with columns:
            ``[game_id, season, week, home_team, away_team, home_spread, total,
            home_moneyline, away_moneyline]``.

        Raises:
            ValueError: If neither a CSV path nor a PBP ``DataFrame`` is
                        available for synthetic generation.
        """
        if self.csv_path is not None and self.csv_path.exists():
            logger.info("Loading real market lines from %s", self.csv_path)
            df = pd.read_csv(self.csv_path)
            if "season" in df.columns:
                df = df[df["season"].isin(seasons)]
            return df.reset_index(drop=True)

        if pbp is None:
            raise ValueError(
                "No market-lines CSV configured and no PBP DataFrame supplied "
                "for synthetic generation."
            )

        logger.info("Generating synthetic closing lines from PBP data.")
        return self._generate_synthetic_lines(pbp, rng=rng)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _generate_synthetic_lines(
        self,
        pbp: pd.DataFrame,
        rng: np.random.Generator | None = None,
    ) -> pd.DataFrame:
        """Build synthetic closing lines by perturbing true game outcomes.

        Algorithm:
        1. Aggregate final scores per game.
        2. Compute true margin = home_score - away_score and true total.
        3. Add calibrated Gaussian noise to get synthetic spread and total.
        4. Convert spread → home-win probability via a probit model with
           ``margin_std`` as the effective σ:
           ``P(home wins) = Φ(-spread / margin_std)``.
        5. Convert win probabilities to American moneylines.

        Args:
            pbp: Play-by-play ``DataFrame`` with columns
                 ``[game_id, season, week, home_team, away_team,
                 posteam_score, defteam_score, posteam]``.
            rng: Optional random-number generator for reproducibility.

        Returns:
            Synthetic market-lines ``DataFrame``.
        """
        rng = rng or np.random.default_rng(42)

        required = {"game_id", "home_team", "away_team", "posteam", "posteam_score", "defteam_score"}
        missing_cols = required - set(pbp.columns)
        if missing_cols:
            raise ValueError(f"PBP is missing columns needed for synthetic lines: {missing_cols}")

        # Identify home/away final scores: take the last play of each game
        last_plays = (
            pbp.sort_values("play_id")
            .groupby("game_id")
            .last()
            .reset_index()
        )

        def _get_home_score(row: pd.Series) -> float:
            if row["posteam"] == row["home_team"]:
                return row["posteam_score"]
            return row["defteam_score"]

        def _get_away_score(row: pd.Series) -> float:
            if row["posteam"] == row["away_team"]:
                return row["posteam_score"]
            return row["defteam_score"]

        last_plays["home_score"] = last_plays.apply(_get_home_score, axis=1)
        last_plays["away_score"] = last_plays.apply(_get_away_score, axis=1)

        last_plays["actual_margin"] = last_plays["home_score"] - last_plays["away_score"]
        last_plays["actual_total"] = last_plays["home_score"] + last_plays["away_score"]

        n = len(last_plays)
        noise_spread = rng.normal(0, self.spread_noise_std, size=n)
        noise_total = rng.normal(0, self.total_noise_std, size=n)

        # Synthetic spread: from market perspective, negative = home favoured
        # Convention: spread is how many points home gives to away (positive = home favoured)
        # We set home_spread = -(actual_margin + noise) so it reads like a bookmaker spread
        synthetic_spread = -(last_plays["actual_margin"].values + noise_spread)
        synthetic_total = last_plays["actual_total"].values + noise_total
        synthetic_total = np.maximum(synthetic_total, 25.0)  # floor

        # P(home wins) via probit: if home_spread < 0 home is favoured
        home_win_prob = stats.norm.cdf(-synthetic_spread / self.margin_std)
        away_win_prob = 1.0 - home_win_prob

        home_ml = np.array([prob_to_american(float(p)) for p in home_win_prob])
        away_ml = np.array([prob_to_american(float(p)) for p in away_win_prob])

        out = pd.DataFrame(
            {
                "game_id": last_plays["game_id"].values,
                "season": last_plays["season"].values if "season" in last_plays.columns else np.nan,
                "week": last_plays["week"].values if "week" in last_plays.columns else np.nan,
                "home_team": last_plays["home_team"].values,
                "away_team": last_plays["away_team"].values,
                "home_spread": synthetic_spread.round(1),
                "total": synthetic_total.round(1),
                "home_moneyline": home_ml,
                "away_moneyline": away_ml,
            }
        )
        return out.reset_index(drop=True)
