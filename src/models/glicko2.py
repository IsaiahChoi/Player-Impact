"""Glicko-2 rating system implementation.

Follows the exact algorithm described in:

    Glickman, M. E. (2012). *Example of the Glicko-2 system.*
    Retrieved from http://www.glicko.net/glicko/glicko2.pdf

The Glicko-2 scale uses an internal *μ* (mu) in the range approximately
[-3, 3] converted from Glicko-1 ratings via:

    μ = (rating - 1500) / 173.7178

All public-facing methods work on the standard Glicko-1 scale (rating ≈ 1500)
and convert internally as needed.
"""

from __future__ import annotations

import logging
import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.utils.data_utils import sigmoid

logger = logging.getLogger(__name__)

# Conversion factor between Glicko-1 and Glicko-2 internal scales
_GLICKO_SCALE: float = 173.7178
_DEFAULT_MU: float = 1500.0
_DEFAULT_PHI: float = 350.0
_DEFAULT_SIGMA: float = 0.06


@dataclass
class Glicko2Rating:
    """Container for a single Glicko-2 rating.

    All values are stored on the **Glicko-1 scale** (rating ≈ 1500) for
    readability.  Internal Glicko-2 calculations use the conversion
    ``μ_internal = (mu - 1500) / 173.7178``.

    Args:
        mu: Rating (Glicko-1 scale, default 1500).
        phi: Rating deviation (Glicko-1 scale, default 350).
        sigma: Volatility parameter (Glicko-2 scale, unitless, default 0.06).
    """

    mu: float = _DEFAULT_MU
    phi: float = _DEFAULT_PHI
    sigma: float = _DEFAULT_SIGMA

    # ------------------------------------------------------------------
    # Internal-scale properties (read-only)
    # ------------------------------------------------------------------

    @property
    def mu_internal(self) -> float:
        """Return μ on the Glicko-2 internal scale."""
        return (self.mu - 1500.0) / _GLICKO_SCALE

    @property
    def phi_internal(self) -> float:
        """Return φ on the Glicko-2 internal scale."""
        return self.phi / _GLICKO_SCALE

    @classmethod
    def from_internal(cls, mu_int: float, phi_int: float, sigma: float) -> "Glicko2Rating":
        """Construct a ``Glicko2Rating`` from internal-scale values.

        Args:
            mu_int: Internal μ.
            phi_int: Internal φ.
            sigma: Volatility (same scale in both representations).

        Returns:
            New ``Glicko2Rating`` on the Glicko-1 scale.
        """
        return cls(
            mu=mu_int * _GLICKO_SCALE + 1500.0,
            phi=phi_int * _GLICKO_SCALE,
            sigma=sigma,
        )


class Glicko2System:
    """Full Glicko-2 rating system for teams and players.

    Args:
        tau: System constant (τ) controlling how quickly volatility changes.
             Glickman recommends τ ∈ [0.3, 1.2].  Default 0.5.
        default_mu: Initial Glicko-1 rating for new contestants.
        default_phi: Initial rating deviation for new contestants.
        default_sigma: Initial volatility for new contestants.
    """

    def __init__(
        self,
        tau: float = 0.5,
        default_mu: float = _DEFAULT_MU,
        default_phi: float = _DEFAULT_PHI,
        default_sigma: float = _DEFAULT_SIGMA,
    ) -> None:
        self.tau: float = tau
        self.default_mu: float = default_mu
        self.default_phi: float = default_phi
        self.default_sigma: float = default_sigma
        self._ratings: dict[str, Glicko2Rating] = {}

    # ------------------------------------------------------------------
    # Public high-level API
    # ------------------------------------------------------------------

    def rate_season(self, game_results: pd.DataFrame) -> pd.DataFrame:
        """Update team Glicko-2 ratings week by week and return a history.

        Args:
            game_results: ``DataFrame`` with columns
                ``[season, week, team, opponent, score, opp_score]``.
                ``score`` and ``opp_score`` are integer points scored.

        Returns:
            ``DataFrame`` with columns
            ``[season, week, team, glicko_mu, glicko_phi, glicko_sigma,
            win_prob_vs_avg]``.  One row per ``(season, week, team)`` after
            ratings have been updated for that week.
        """
        required = {"season", "week", "team", "opponent", "score", "opp_score"}
        missing = required - set(game_results.columns)
        if missing:
            raise ValueError(f"game_results missing columns: {missing}")

        self._ratings = {}  # Reset for a clean run
        rows: list[dict[str, Any]] = []

        seasons_weeks = (
            game_results[["season", "week"]]
            .drop_duplicates()
            .sort_values(["season", "week"])
        )

        for _, sw in seasons_weeks.iterrows():
            season, week = int(sw["season"]), int(sw["week"])
            period_games = game_results[
                (game_results["season"] == season) & (game_results["week"] == week)
            ]

            # Collect opponents and scaled scores for each team
            matchups: dict[str, tuple[list[Glicko2Rating], list[float]]] = {}
            for _, game_row in period_games.iterrows():
                t = str(game_row["team"])
                opp = str(game_row["opponent"])
                # Margin-based score scaled to [0,1]
                sc = float(
                    sigmoid(
                        (float(game_row["score"]) - float(game_row["opp_score"])) / 14.0
                    )
                )
                opp_sc = 1.0 - sc

                if t not in matchups:
                    matchups[t] = ([], [])
                opp_rating = self._get_or_create(opp)
                matchups[t][0].append(deepcopy(opp_rating))
                matchups[t][1].append(sc)

                if opp not in matchups:
                    matchups[opp] = ([], [])
                t_rating = self._get_or_create(t)
                matchups[opp][0].append(deepcopy(t_rating))
                matchups[opp][1].append(opp_sc)

            # Update all teams simultaneously (use pre-period ratings for opponents)
            new_ratings: dict[str, Glicko2Rating] = {}
            for team, (opponents, scores) in matchups.items():
                current = self._get_or_create(team)
                new_ratings[team] = self._update_rating(current, opponents, scores)

            for team, new_rating in new_ratings.items():
                self._ratings[team] = new_rating

            # Inflate phi for teams that did not play (unrated period)
            all_active = set(matchups.keys())
            for team, rating in self._ratings.items():
                if team not in all_active:
                    # Increase phi to reflect uncertainty during inactive period
                    phi_int = math.sqrt(rating.phi_internal**2 + rating.sigma**2)
                    self._ratings[team] = Glicko2Rating.from_internal(
                        rating.mu_internal, phi_int, rating.sigma
                    )

            # Record ratings after this week
            avg_rating = Glicko2Rating()  # 1500/350 reference opponent
            for team in sorted(self._ratings):
                r = self._ratings[team]
                rows.append(
                    {
                        "season": season,
                        "week": week,
                        "team": team,
                        "glicko_mu": round(r.mu, 2),
                        "glicko_phi": round(r.phi, 2),
                        "glicko_sigma": round(r.sigma, 6),
                        "win_prob_vs_avg": round(
                            self._E(r.mu_internal, avg_rating.mu_internal, avg_rating.phi_internal), 4
                        ),
                    }
                )

        logger.info("Glicko-2 team ratings computed: %d rows.", len(rows))
        return pd.DataFrame(rows)

    def rate_players(self, player_game_data: pd.DataFrame) -> pd.DataFrame:
        """Rate individual players using EPA per play as the performance signal.

        Each week a player "plays against" the average (a fixed reference
        opponent at μ=0 on the internal scale).  The outcome score is:

            ``s = sigmoid(epa_per_play × 10)``

        so positive EPA maps to scores > 0.5 (beats the average).

        Args:
            player_game_data: ``DataFrame`` with columns
                ``[player_id, player_name, game_id, season, week]`` and at
                least one of ``epa_per_dropback``, ``epa_per_rush``,
                ``epa_per_target``.  The first non-NaN EPA column found is
                used.

        Returns:
            ``DataFrame`` with columns
            ``[season, week, player_id, player_name, glicko_mu, glicko_phi,
            glicko_sigma]``.
        """
        epa_cols = [c for c in ["epa_per_dropback", "epa_per_rush", "epa_per_target"]
                    if c in player_game_data.columns]
        if not epa_cols:
            raise ValueError(
                "player_game_data must contain at least one of: "
                "epa_per_dropback, epa_per_rush, epa_per_target"
            )

        pg = player_game_data.copy()
        pg["epa"] = pg[epa_cols].bfill(axis=1).iloc[:, 0]

        self._ratings = {}
        rows: list[dict[str, Any]] = []

        seasons_weeks = (
            pg[["season", "week"]].drop_duplicates().sort_values(["season", "week"])
        )

        avg_ref = Glicko2Rating()  # fixed average opponent

        for _, sw in seasons_weeks.iterrows():
            season, week = int(sw["season"]), int(sw["week"])
            period = pg[(pg["season"] == season) & (pg["week"] == week)]

            new_ratings: dict[str, Glicko2Rating] = {}
            for _, prow in period.iterrows():
                pid = str(prow["player_id"])
                epa_val = prow["epa"]
                if pd.isna(epa_val):
                    continue
                sc = float(sigmoid(float(epa_val) * 10.0))
                current = self._get_or_create(pid)
                new_ratings[pid] = self._update_rating(
                    current, [deepcopy(avg_ref)], [sc]
                )

            for pid, new_rating in new_ratings.items():
                self._ratings[pid] = new_rating

            for _, prow in period.dropna(subset=["player_id"]).iterrows():
                pid = str(prow["player_id"])
                r = self._ratings.get(pid, Glicko2Rating())
                rows.append(
                    {
                        "season": season,
                        "week": week,
                        "player_id": pid,
                        "player_name": prow.get("player_name", pid),
                        "glicko_mu": round(r.mu, 2),
                        "glicko_phi": round(r.phi, 2),
                        "glicko_sigma": round(r.sigma, 6),
                    }
                )

        logger.info("Glicko-2 player ratings computed: %d rows.", len(rows))
        return pd.DataFrame(rows).drop_duplicates(subset=["season", "week", "player_id"])

    # ------------------------------------------------------------------
    # Core Glicko-2 algorithm (internal scale)
    # ------------------------------------------------------------------

    def _g(self, phi: float) -> float:
        """Compute the g-function: g(φ) = 1 / sqrt(1 + 3φ² / π²).

        Args:
            phi: Rating deviation on the internal scale.

        Returns:
            Scalar g-value.
        """
        return 1.0 / math.sqrt(1.0 + 3.0 * phi**2 / math.pi**2)

    def _E(self, mu: float, mu_j: float, phi_j: float) -> float:
        """Expected score for player with rating μ against opponent (μ_j, φ_j).

        Implements E(s | μ, μ_j, φ_j) = 1 / (1 + exp(-g(φ_j)(μ - μ_j))).

        Args:
            mu: Player's internal rating.
            mu_j: Opponent's internal rating.
            phi_j: Opponent's internal rating deviation.

        Returns:
            Expected score in (0, 1).
        """
        return 1.0 / (1.0 + math.exp(-self._g(phi_j) * (mu - mu_j)))

    def _new_volatility(
        self,
        sigma: float,
        phi: float,
        delta: float,
        v: float,
    ) -> float:
        """Compute updated volatility via the Illinois root-finding algorithm.

        Implements step 5 of Glickman (2012), solving for σ′ such that

            f(σ′) = 0

        where f is defined in terms of ``delta``, ``v``, ``phi``, ``sigma``,
        and ``tau``.

        Args:
            sigma: Current volatility σ.
            phi: Current rating deviation φ (internal scale).
            delta: Δ = v × Σ_j g(φ_j)(s_j - E_j) (the update direction).
            v: Variance of expected score v = (Σ_j g(φ_j)² E_j(1-E_j))⁻¹.

        Returns:
            Updated volatility σ′.
        """
        tau = self.tau
        a = math.log(sigma**2)
        epsilon = 1e-6

        def f(x: float) -> float:
            ex = math.exp(x)
            num = ex * (delta**2 - phi**2 - v - ex)
            denom = 2.0 * (phi**2 + v + ex) ** 2
            return num / denom - (x - a) / tau**2

        # Initial bracket [A, B]
        A = a
        if delta**2 > phi**2 + v:
            B = math.log(delta**2 - phi**2 - v)
        else:
            k = 1
            while f(a - k * tau) < 0:
                k += 1
            B = a - k * tau

        fa, fb = f(A), f(B)

        # Illinois method
        for _ in range(100):
            C = A + (A - B) * fa / (fb - fa)
            fc = f(C)
            if fc * fb < 0:
                A, fa = B, fb
            else:
                fa = fa / 2.0
            B, fb = C, fc
            if abs(B - A) < epsilon:
                break

        return math.exp(B / 2.0)

    def _update_rating(
        self,
        player: Glicko2Rating,
        opponents: list[Glicko2Rating],
        scores: list[float],
    ) -> Glicko2Rating:
        """Apply a full Glicko-2 update step.

        Implements steps 3–7 of Glickman (2012).

        Args:
            player: Current rating of the player being updated.
            opponents: Ratings of the opponents faced this period.
            scores: Outcome scores in [0, 1], one per opponent.

        Returns:
            Updated ``Glicko2Rating``.
        """
        mu = player.mu_internal
        phi = player.phi_internal
        sigma = player.sigma

        if not opponents:
            # No games played — inflate phi only
            phi_new_int = math.sqrt(phi**2 + sigma**2)
            return Glicko2Rating.from_internal(mu, phi_new_int, sigma)

        # Step 3: compute v (estimated variance of player's performance)
        v_inv = 0.0
        for opp in opponents:
            g_j = self._g(opp.phi_internal)
            e_j = self._E(mu, opp.mu_internal, opp.phi_internal)
            v_inv += g_j**2 * e_j * (1.0 - e_j)
        v = 1.0 / v_inv if v_inv > 0 else 1e6

        # Step 4: compute delta (estimated improvement)
        delta_inner = 0.0
        for opp, s_j in zip(opponents, scores):
            g_j = self._g(opp.phi_internal)
            e_j = self._E(mu, opp.mu_internal, opp.phi_internal)
            delta_inner += g_j * (s_j - e_j)
        delta = v * delta_inner

        # Step 5: new volatility
        sigma_new = self._new_volatility(sigma, phi, delta, v)

        # Step 6: pre-rating period deviation
        phi_star = math.sqrt(phi**2 + sigma_new**2)

        # Step 7: new rating and deviation
        phi_new = 1.0 / math.sqrt(1.0 / phi_star**2 + 1.0 / v)
        mu_new = mu + phi_new**2 * delta_inner

        return Glicko2Rating.from_internal(mu_new, phi_new, sigma_new)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_or_create(self, entity_id: str) -> Glicko2Rating:
        """Return existing rating or initialise a new one with defaults.

        Args:
            entity_id: Team name or player ID string.

        Returns:
            ``Glicko2Rating`` for the entity.
        """
        if entity_id not in self._ratings:
            self._ratings[entity_id] = Glicko2Rating(
                mu=self.default_mu,
                phi=self.default_phi,
                sigma=self.default_sigma,
            )
        return self._ratings[entity_id]
