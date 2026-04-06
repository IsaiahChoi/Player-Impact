"""Monte Carlo game outcome simulator using posterior samples.

Draws from the full posterior distribution of the Bayesian hierarchical model
to simulate individual game scoring outcomes.  Each simulated game:

1. Samples one draw from the posterior (random index into the trace).
2. Computes log-intensity for home and away offenses.
3. Samples points from the Negative Binomial likelihood.

By repeating this process ``n_sims`` times, we obtain a Monte Carlo
distribution over all game statistics of interest: win probabilities,
spread distribution, and total distribution.
"""

from __future__ import annotations

import logging
from typing import Any

import arviz as az
import numpy as np

logger = logging.getLogger(__name__)


class BayesianGameSimulator:
    """Simulate game outcomes by sampling from the hierarchical model posterior.

    Args:
        trace: ``az.InferenceData`` returned by
               :meth:`~src.models.hierarchical_scoring.HierarchicalScoringModel.fit`.
        team_idx_map: Mapping ``{team_name: int_index}`` (from the fitted model).
        player_idx_map: Mapping ``{player_id: int_index}`` (from the fitted model).
    """

    def __init__(
        self,
        trace: az.InferenceData,
        team_idx_map: dict[str, int],
        player_idx_map: dict[str, int],
    ) -> None:
        self.trace = trace
        self.team_idx_map = team_idx_map
        self.player_idx_map = player_idx_map
        self._posterior = trace.posterior

        # Pre-extract posterior arrays for speed
        self._intercept = self._posterior["intercept"].values.ravel()  # (total_draws,)
        self._off = self._posterior["off"].values.reshape(-1, self._posterior["off"].shape[-1])
        self._def = self._posterior["def_"].values.reshape(-1, self._posterior["def_"].shape[-1])
        self._player_effect = self._posterior["player_effect"].values.reshape(
            -1, self._posterior["player_effect"].shape[-1]
        )
        self._alpha_nb = self._posterior["alpha_nb"].values.ravel()
        self._beta_rest = self._posterior["beta_rest"].values.ravel()
        self._beta_fatigue = self._posterior["beta_fatigue"].values.ravel()
        self._beta_home = self._posterior["beta_home"].values.ravel()

        self._n_draws = len(self._intercept)
        logger.info("Simulator initialised with %d posterior draws.", self._n_draws)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def simulate_game(
        self,
        home_team: str,
        away_team: str,
        home_lineup: list[str],
        away_lineup: list[str],
        home_rest_days: float = 7.0,
        away_rest_days: float = 7.0,
        home_fatigue: float = 0.0,
        away_fatigue: float = 0.0,
        n_sims: int = 10_000,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Simulate ``n_sims`` games between two teams.

        Args:
            home_team: Home team name (must be in ``team_idx_map``).
            away_team: Away team name (must be in ``team_idx_map``).
            home_lineup: List of player IDs in the home lineup.
            away_lineup: List of player IDs in the away lineup.
            home_rest_days: Days of rest for the home team (raw, not standardised).
            away_rest_days: Days of rest for the away team.
            home_fatigue: Fatigue proxy for the home team (raw scale).
            away_fatigue: Fatigue proxy for the away team.
            n_sims: Number of Monte Carlo simulations to run.
            seed: NumPy random seed for reproducibility.

        Returns:
            Dictionary with keys:

            * ``"home_points_dist"`` — ``np.ndarray`` of shape ``(n_sims,)``.
            * ``"away_points_dist"`` — ``np.ndarray`` of shape ``(n_sims,)``.
            * ``"home_win_prob"`` — float in [0, 1].
            * ``"away_win_prob"`` — float in [0, 1].
            * ``"tie_prob"`` — float in [0, 1].
            * ``"spread_dist"`` — home minus away points array.
            * ``"total_dist"`` — home plus away points array.
            * ``"spread_mean"`` — float (positive = home favoured).
            * ``"total_mean"`` — float.

        Raises:
            KeyError: If a team name is not in ``team_idx_map``.
        """
        if home_team not in self.team_idx_map:
            raise KeyError(
                f"Home team '{home_team}' not found in team index. "
                f"Available: {sorted(self.team_idx_map)[:10]}"
            )
        if away_team not in self.team_idx_map:
            raise KeyError(
                f"Away team '{away_team}' not found in team index. "
                f"Available: {sorted(self.team_idx_map)[:10]}"
            )

        rng = np.random.default_rng(seed)
        draw_indices = rng.integers(0, self._n_draws, size=n_sims)

        home_ti = self.team_idx_map[home_team]
        away_ti = self.team_idx_map[away_team]

        # Mean player effect for each lineup
        home_pe_mean = self._lineup_player_effect_mean(home_lineup, draw_indices)
        away_pe_mean = self._lineup_player_effect_mean(away_lineup, draw_indices)

        # Normalise covariates (use hard-coded approximate stats from training data)
        # In production, pass the scaler from the model; here we use reasonable defaults.
        rest_std = 3.5  # approximate std of rest_days in NFL data
        rest_mean_val = 7.0
        home_rest_std = (home_rest_days - rest_mean_val) / rest_std
        away_rest_std = (away_rest_days - rest_mean_val) / rest_std
        fatigue_std_val = 1.0  # normalise fatigue proxy to unit scale if already standardised

        # Posterior samples for this draw index
        intercept = self._intercept[draw_indices]
        off = self._off[draw_indices]
        def_ = self._def[draw_indices]
        alpha_nb = self._alpha_nb[draw_indices]
        beta_rest = self._beta_rest[draw_indices]
        beta_fatigue = self._beta_fatigue[draw_indices]
        beta_home = self._beta_home[draw_indices]

        log_mu_home = (
            intercept
            + off[:, home_ti]
            + def_[:, away_ti]
            + home_pe_mean
            + beta_rest * home_rest_std
            + beta_fatigue * home_fatigue * fatigue_std_val
            + beta_home * 1.0  # home indicator = 1
        )
        log_mu_away = (
            intercept
            + off[:, away_ti]
            + def_[:, home_ti]
            + away_pe_mean
            + beta_rest * away_rest_std
            + beta_fatigue * away_fatigue * fatigue_std_val
            + beta_home * 0.0  # away indicator = 0
        )

        mu_home = np.exp(log_mu_home)
        mu_away = np.exp(log_mu_away)

        # Sample from Negative Binomial
        home_points = self._sample_negbinom(mu_home, alpha_nb, rng)
        away_points = self._sample_negbinom(mu_away, alpha_nb, rng)

        spread = home_points - away_points  # positive = home wins by that margin
        total = home_points + away_points

        home_win_prob = float(np.mean(home_points > away_points))
        away_win_prob = float(np.mean(away_points > home_points))
        tie_prob = float(np.mean(home_points == away_points))

        logger.info(
            "Simulated %s vs %s (%d sims): home_win=%.3f, spread_mean=%.1f, total_mean=%.1f",
            home_team, away_team, n_sims, home_win_prob, spread.mean(), total.mean(),
        )

        return {
            "home_points_dist": home_points,
            "away_points_dist": away_points,
            "home_win_prob": home_win_prob,
            "away_win_prob": away_win_prob,
            "tie_prob": tie_prob,
            "spread_dist": spread,
            "total_dist": total,
            "spread_mean": float(spread.mean()),
            "total_mean": float(total.mean()),
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _lineup_player_effect_mean(
        self,
        player_ids: list[str],
        draw_indices: np.ndarray,
    ) -> np.ndarray:
        """Compute mean player effect for a lineup across posterior draws.

        Args:
            player_ids: List of player ID strings.
            draw_indices: 1-D array of posterior draw indices of length ``n_sims``.

        Returns:
            Array of shape ``(n_sims,)`` with the mean player effect for each draw.
        """
        valid_indices = [
            self.player_idx_map[pid]
            for pid in player_ids
            if pid in self.player_idx_map
        ]
        if not valid_indices:
            return np.zeros(len(draw_indices), dtype=np.float64)

        # player_effect: (total_draws, n_players)
        lineup_effects = self._player_effect[np.ix_(draw_indices, valid_indices)]
        return lineup_effects.mean(axis=1)

    @staticmethod
    def _sample_negbinom(
        mu: np.ndarray,
        alpha: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample from a Negative Binomial with mean ``mu`` and dispersion ``alpha``.

        Parameterisation: NegBin(r=alpha, p=alpha/(alpha+mu)).

        Args:
            mu: Array of means, shape ``(n_sims,)``.
            alpha: Array of dispersion parameters, shape ``(n_sims,)``.
            rng: NumPy random generator.

        Returns:
            Integer array of sampled counts, shape ``(n_sims,)``.
        """
        # Clip to avoid numerical issues
        mu = np.clip(mu, 1e-3, 1e3)
        alpha = np.clip(alpha, 1e-3, 1e3)
        p = alpha / (alpha + mu)
        return rng.negative_binomial(n=alpha, p=p).astype(int)
