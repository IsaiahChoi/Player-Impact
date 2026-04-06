"""Bayesian hierarchical scoring model for NFL game outcomes.

Decomposes team points scored into:

* Team-level offensive and defensive random effects (non-centered).
* Player-level random effects — the mean player effect for lineup members
  is blended into the linear predictor via a sparse weight matrix.
* Game-level covariates: home-field advantage, rest days, and a fatigue proxy.

The likelihood is Negative Binomial to accommodate the overdispersion
typical of NFL scoring distributions.  Sampling uses PyMC 5+ with NUTS
and non-centered parameterisation throughout to minimise divergences.
"""

from __future__ import annotations

import logging
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.stats import rankdata

logger = logging.getLogger(__name__)


class HierarchicalScoringModel:
    """Bayesian hierarchical model for NFL team scoring.

    The model treats each (game_id, team) pair as one observation and
    factorises the expected log-score as:

    .. code-block:: none

        log μ_i = intercept
                + off[team_i]
                + def_[opp_i]
                + (1/K) Σ_{j ∈ lineup_i} player_effect[j]
                + β_rest  * rest_days_std_i
                + β_fatigue * fatigue_std_i
                + β_home  * is_home_i

    where all random effects are non-centred for efficient NUTS sampling.

    Args:
        config: Optional configuration dictionary.  Recognises keys
                ``draws``, ``tune``, ``chains``, ``target_accept``,
                and ``random_seed`` under a ``model`` sub-dict.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = config or {}
        self._model_cfg: dict[str, Any] = self.config.get("model", self.config)

        # Set after build_model()
        self._unique_teams: list[str] = []
        self._unique_players: list[str] = []
        self._team_to_idx: dict[str, int] = {}
        self._player_to_idx: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Model construction
    # ------------------------------------------------------------------

    def build_model(
        self,
        game_data: pd.DataFrame,
        player_data: pd.DataFrame,
    ) -> pm.Model:
        """Construct the PyMC hierarchical model.

        Args:
            game_data: One row per (game_id, team) with columns:
                ``game_id, team, opponent, points_scored, season, week,
                is_home, rest_days, fatigue_proxy``.
                ``rest_days`` and ``fatigue_proxy`` may be absent or NaN,
                in which case they are filled with 0.
            player_data: Per-player-game ``DataFrame`` with columns
                ``player_id, game_id, team`` and at least one EPA column.
                Used to determine which players were in each game's lineup.

        Returns:
            Compiled ``pm.Model`` object.

        Raises:
            ValueError: If required columns are absent from ``game_data``.
        """
        required = {"game_id", "team", "opponent", "points_scored"}
        missing = required - set(game_data.columns)
        if missing:
            raise ValueError(f"game_data missing required columns: {missing}")

        gd = game_data.copy().reset_index(drop=True)

        # ------------------------------------------------------------------
        # Index mappings
        # ------------------------------------------------------------------
        self._unique_teams = sorted(
            set(gd["team"].tolist()) | set(gd["opponent"].tolist())
        )
        self._team_to_idx = {t: i for i, t in enumerate(self._unique_teams)}

        self._unique_players = sorted(player_data["player_id"].dropna().unique().tolist())
        self._player_to_idx = {p: i for i, p in enumerate(self._unique_players)}

        n_obs = len(gd)
        n_teams = len(self._unique_teams)
        n_players = len(self._unique_players)

        # Integer index arrays
        team_idx = np.array([self._team_to_idx[t] for t in gd["team"]], dtype=int)
        opp_idx = np.array([self._team_to_idx[t] for t in gd["opponent"]], dtype=int)

        # ------------------------------------------------------------------
        # Covariates
        # ------------------------------------------------------------------
        is_home = gd.get("is_home", pd.Series(np.zeros(n_obs))).fillna(0).values.astype(float)

        rest_days_raw = gd.get("rest_days", pd.Series(np.zeros(n_obs))).fillna(7).values.astype(float)
        rest_mean, rest_std = rest_days_raw.mean(), rest_days_raw.std() + 1e-6
        rest_days_std = (rest_days_raw - rest_mean) / rest_std

        fatigue_raw = gd.get("fatigue_proxy", pd.Series(np.zeros(n_obs))).fillna(0).values.astype(float)
        fatigue_mean, fatigue_std = fatigue_raw.mean(), fatigue_raw.std() + 1e-6
        fatigue_std_arr = (fatigue_raw - fatigue_mean) / fatigue_std

        # ------------------------------------------------------------------
        # Sparse lineup weight matrix  W  (n_obs × n_players)
        # ------------------------------------------------------------------
        W = self._build_lineup_weight_matrix(gd, player_data, n_obs, n_players)

        # ------------------------------------------------------------------
        # Observed points
        # ------------------------------------------------------------------
        observed_points = gd["points_scored"].fillna(0).values.astype(int)

        # ------------------------------------------------------------------
        # PyMC model
        # ------------------------------------------------------------------
        with pm.Model() as model:

            # ---- Hyperpriors -------------------------------------------
            mu_off = pm.Normal("mu_off", mu=0, sigma=1)
            sigma_off = pm.HalfNormal("sigma_off", sigma=0.5)
            mu_def = pm.Normal("mu_def", mu=0, sigma=1)
            sigma_def = pm.HalfNormal("sigma_def", sigma=0.5)

            sigma_player = pm.HalfNormal("sigma_player", sigma=0.3)

            # ---- Team effects (non-centred) ----------------------------
            off_raw = pm.Normal("off_raw", mu=0, sigma=1, shape=n_teams)
            off = pm.Deterministic("off", mu_off + sigma_off * off_raw)

            def_raw = pm.Normal("def_raw", mu=0, sigma=1, shape=n_teams)
            def_ = pm.Deterministic("def_", mu_def + sigma_def * def_raw)

            # ---- Player effects (non-centred) --------------------------
            player_raw = pm.Normal("player_raw", mu=0, sigma=1, shape=n_players)
            player_effect = pm.Deterministic("player_effect", sigma_player * player_raw)

            # ---- Covariates --------------------------------------------
            beta_rest = pm.Normal("beta_rest", mu=0, sigma=0.2)
            beta_fatigue = pm.Normal("beta_fatigue", mu=0, sigma=0.2)
            beta_home = pm.Normal("beta_home", mu=0, sigma=0.2)

            # ---- Intercept ---------------------------------------------
            intercept = pm.Normal("intercept", mu=np.log(22), sigma=0.5)

            # ---- Lineup player effect (sparse matrix multiply) ---------
            # W is a pytensor shared constant; player_effect is a vector.
            # lineup_pe_mean[i] = sum_j W[i,j] * player_effect[j]
            W_pt = pt.as_tensor_variable(W.astype(np.float32))
            lineup_player_effect_mean = pt.dot(W_pt, player_effect)

            # ---- Linear predictor --------------------------------------
            log_mu = (
                intercept
                + off[team_idx]
                + def_[opp_idx]
                + lineup_player_effect_mean
                + beta_rest * rest_days_std
                + beta_fatigue * fatigue_std_arr
                + beta_home * is_home
            )

            # ---- Likelihood --------------------------------------------
            alpha_nb = pm.HalfNormal("alpha_nb", sigma=5)
            _ = pm.NegativeBinomial(
                "points",
                mu=pm.math.exp(log_mu),
                alpha=alpha_nb,
                observed=observed_points,
            )

        logger.info(
            "Model built: %d observations, %d teams, %d players.",
            n_obs, n_teams, n_players,
        )
        return model

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def fit(
        self,
        model: pm.Model,
        draws: int | None = None,
        tune: int | None = None,
        chains: int | None = None,
        target_accept: float | None = None,
    ) -> az.InferenceData:
        """Sample the posterior using NUTS.

        Args:
            model: Compiled ``pm.Model`` from :meth:`build_model`.
            draws: Posterior draws per chain (default from config or 2000).
            tune: Tuning steps per chain (default from config or 2000).
            chains: Number of parallel chains (default from config or 4).
            target_accept: NUTS target acceptance rate (default 0.95).

        Returns:
            ``arviz.InferenceData`` containing posterior samples.
        """
        cfg = self._model_cfg
        draws = draws or int(cfg.get("draws", 2000))
        tune = tune or int(cfg.get("tune", 2000))
        chains = chains or int(cfg.get("chains", 4))
        target_accept = target_accept or float(cfg.get("target_accept", 0.95))
        seed = int(cfg.get("random_seed", 42))

        logger.info(
            "Sampling: draws=%d, tune=%d, chains=%d, target_accept=%.2f",
            draws, tune, chains, target_accept,
        )
        with model:
            trace = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                nuts_sampler="nutpie" if _nutpie_available() else "pymc",
                target_accept=target_accept,
                random_seed=seed,
                progressbar=True,
                idata_kwargs={"log_likelihood": True},
            )
        return trace

    # ------------------------------------------------------------------
    # Posterior extraction
    # ------------------------------------------------------------------

    def extract_effects(self, trace: az.InferenceData) -> dict[str, pd.DataFrame]:
        """Extract posterior summaries for teams, players, and covariates.

        Args:
            trace: ``InferenceData`` returned by :meth:`fit`.

        Returns:
            Dictionary with keys:

            * ``"team_offense"`` — ``DataFrame`` with columns
              ``[team, mean, sd, hdi_3%, hdi_97%]``.
            * ``"team_defense"`` — same schema.
            * ``"player_effects"`` — ``DataFrame`` with columns
              ``[player_id, player_name, mean, sd, hdi_3%, hdi_97%]``.
            * ``"coefficients"`` — ``DataFrame`` with columns
              ``[covariate, mean, sd, hdi_3%, hdi_97%]``.
        """
        posterior = trace.posterior

        def _summarise_vector(
            samples: np.ndarray,  # shape: (chains, draws, n)
            names: list[str],
            id_col: str,
        ) -> pd.DataFrame:
            flat = samples.reshape(-1, samples.shape[-1])  # (chains*draws, n)
            means = flat.mean(axis=0)
            sds = flat.std(axis=0)
            hdis = az.hdi(samples, hdi_prob=0.94)  # shape (n, 2)
            return pd.DataFrame(
                {
                    id_col: names,
                    "mean": means,
                    "sd": sds,
                    "hdi_3%": hdis[:, 0],
                    "hdi_97%": hdis[:, 1],
                }
            )

        # Team offense
        off_samples = posterior["off"].values  # (chains, draws, n_teams)
        team_offense = _summarise_vector(off_samples, self._unique_teams, "team")

        # Team defense
        def_samples = posterior["def_"].values
        team_defense = _summarise_vector(def_samples, self._unique_teams, "team")

        # Player effects
        pe_samples = posterior["player_effect"].values  # (chains, draws, n_players)
        player_df = _summarise_vector(pe_samples, self._unique_players, "player_id")
        player_df["player_name"] = player_df["player_id"]  # placeholder; enrich externally
        player_df = player_df[["player_id", "player_name", "mean", "sd", "hdi_3%", "hdi_97%"]]

        # Scalar covariates
        covariate_names = ["intercept", "beta_rest", "beta_fatigue", "beta_home"]
        coef_rows: list[dict[str, float]] = []
        for cov in covariate_names:
            if cov in posterior:
                vals = posterior[cov].values.ravel()
                hdi = az.hdi(posterior[cov].values, hdi_prob=0.94)
                coef_rows.append(
                    {
                        "covariate": cov,
                        "mean": float(vals.mean()),
                        "sd": float(vals.std()),
                        "hdi_3%": float(hdi[0]),
                        "hdi_97%": float(hdi[1]),
                    }
                )
        coefficients = pd.DataFrame(coef_rows)

        return {
            "team_offense": team_offense,
            "team_defense": team_defense,
            "player_effects": player_df,
            "coefficients": coefficients,
        }

    # ------------------------------------------------------------------
    # Public accessors (for simulator)
    # ------------------------------------------------------------------

    @property
    def team_to_idx(self) -> dict[str, int]:
        """Mapping from team name to integer index used in the model."""
        return self._team_to_idx

    @property
    def player_to_idx(self) -> dict[str, int]:
        """Mapping from player ID to integer index used in the model."""
        return self._player_to_idx

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_lineup_weight_matrix(
        self,
        gd: pd.DataFrame,
        player_data: pd.DataFrame,
        n_obs: int,
        n_players: int,
    ) -> np.ndarray:
        """Construct the dense weight matrix W of shape (n_obs, n_players).

        ``W[i, j] = 1 / |lineup_i|`` if player ``j`` is in the lineup for
        observation ``i``, else ``0``.  This allows the dot product
        ``W @ player_effect`` to compute the mean player effect per lineup
        in a single vectorised operation.

        Args:
            gd: Game-data ``DataFrame`` with row order matching ``team_idx``.
            player_data: Per-player-game features; must contain
                         ``player_id``, ``game_id``, ``team``.
            n_obs: Number of rows in ``gd``.
            n_players: Total number of unique players.

        Returns:
            Float64 array of shape ``(n_obs, n_players)``.
        """
        W = np.zeros((n_obs, n_players), dtype=np.float32)

        # Build lookup: (game_id, team) → list of player indices
        if "player_id" not in player_data.columns or player_data.empty:
            logger.warning("player_data empty — lineup effects will be zero.")
            return W

        pd_valid = player_data.dropna(subset=["player_id", "game_id"]).copy()
        if "team" not in pd_valid.columns:
            return W

        for obs_idx, row in gd.iterrows():
            game_id = row["game_id"]
            team = row["team"]
            mask = (pd_valid["game_id"] == game_id) & (pd_valid["team"] == team)
            player_ids = pd_valid.loc[mask, "player_id"].dropna().unique().tolist()
            valid_indices = [
                self._player_to_idx[pid]
                for pid in player_ids
                if pid in self._player_to_idx
            ]
            if valid_indices:
                weight = 1.0 / len(valid_indices)
                for pidx in valid_indices:
                    W[obs_idx, pidx] = weight  # type: ignore[index]

        return W


# ---------------------------------------------------------------------------
# Internal utility
# ---------------------------------------------------------------------------


def _nutpie_available() -> bool:
    """Return True if ``nutpie`` is importable (faster NUTS sampler)."""
    try:
        import nutpie  # noqa: F401
        return True
    except ImportError:
        return False
