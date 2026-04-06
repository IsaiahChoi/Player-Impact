"""Tests for the Bayesian hierarchical scoring model.

Creates a small synthetic dataset (8 teams, 20 games, 50 players) with known
team effects and verifies that:

1. The model compiles and samples without errors.
2. Posterior team-offense means are positively rank-correlated with the
   ground-truth effects (Spearman r > 0.5).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src.models.hierarchical_scoring import HierarchicalScoringModel


# ---------------------------------------------------------------------------
# Synthetic data factories
# ---------------------------------------------------------------------------

N_TEAMS = 8
N_PLAYERS = 50
N_GAMES = 20
RNG = np.random.default_rng(0)

TEAM_NAMES = [f"T{i}" for i in range(N_TEAMS)]
PLAYER_IDS = [f"P{i:03d}" for i in range(N_PLAYERS)]

# True team offensive effects (log scale, centred at 0)
TRUE_OFF = np.linspace(-0.4, 0.4, N_TEAMS)
# True team defensive effects (higher = stronger defence → lower opponent score)
TRUE_DEF = np.linspace(0.3, -0.3, N_TEAMS)


def _make_game_data() -> pd.DataFrame:
    """Build synthetic (game_id, team) rows with known log-intensities."""
    rows = []
    game_pairs = list(itertools.combinations(TEAM_NAMES, 2))[:N_GAMES]

    for game_idx, (home, away) in enumerate(game_pairs):
        game_id = f"GAME_{game_idx:04d}"
        h_idx = TEAM_NAMES.index(home)
        a_idx = TEAM_NAMES.index(away)

        log_mu_home = np.log(22) + TRUE_OFF[h_idx] + TRUE_DEF[a_idx] + 0.1
        log_mu_away = np.log(22) + TRUE_OFF[a_idx] + TRUE_DEF[h_idx]

        pts_home = RNG.negative_binomial(n=5, p=5 / (5 + np.exp(log_mu_home)))
        pts_away = RNG.negative_binomial(n=5, p=5 / (5 + np.exp(log_mu_away)))

        rows.append(
            {
                "game_id": game_id,
                "team": home,
                "opponent": away,
                "points_scored": int(pts_home),
                "is_home": 1,
                "rest_days": 7.0,
                "fatigue_proxy": 0.0,
                "season": 2023,
                "week": game_idx + 1,
            }
        )
        rows.append(
            {
                "game_id": game_id,
                "team": away,
                "opponent": home,
                "points_scored": int(pts_away),
                "is_home": 0,
                "rest_days": 7.0,
                "fatigue_proxy": 0.0,
                "season": 2023,
                "week": game_idx + 1,
            }
        )

    return pd.DataFrame(rows)


def _make_player_data(game_data: pd.DataFrame) -> pd.DataFrame:
    """Build synthetic player-game features for the N_PLAYERS players."""
    rows = []
    # Assign players to teams (~6-7 per team)
    player_team = {pid: TEAM_NAMES[i % N_TEAMS] for i, pid in enumerate(PLAYER_IDS)}

    for _, row in game_data.iterrows():
        team_players = [p for p, t in player_team.items() if t == row["team"]]
        for pid in team_players:
            rows.append(
                {
                    "player_id": pid,
                    "player_name": pid,
                    "game_id": row["game_id"],
                    "team": row["team"],
                    "season": row["season"],
                    "week": row["week"],
                    "epa_per_dropback": float(RNG.normal(0, 0.1)),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_data():
    """Module-scoped fixture: build once, share across tests."""
    gd = _make_game_data()
    pd_ = _make_player_data(gd)
    return gd, pd_


def test_model_compiles_and_samples(synthetic_data):
    """Model should build and sample (200 draws, 200 tune, 2 chains) without errors."""
    game_data, player_data = synthetic_data
    model_obj = HierarchicalScoringModel()
    model = model_obj.build_model(game_data, player_data)

    trace = model_obj.fit(
        model,
        draws=200,
        tune=200,
        chains=2,
        target_accept=0.90,
    )

    assert trace is not None
    assert "off" in trace.posterior
    assert "def_" in trace.posterior
    assert "player_effect" in trace.posterior
    assert trace.posterior["off"].shape[-1] == N_TEAMS


def test_team_effects_rank_correlation(synthetic_data):
    """Posterior offense means should be rank-correlated with ground truth (Spearman r > 0.5)."""
    game_data, player_data = synthetic_data
    model_obj = HierarchicalScoringModel()
    model = model_obj.build_model(game_data, player_data)
    trace = model_obj.fit(model, draws=200, tune=200, chains=2, target_accept=0.90)

    effects = model_obj.extract_effects(trace)
    team_offense = effects["team_offense"].set_index("team")

    # Align posteriors with true effects
    posterior_means = np.array([team_offense.loc[t, "mean"] for t in TEAM_NAMES])
    rho, pval = spearmanr(TRUE_OFF, posterior_means)

    assert rho > 0.5, (
        f"Spearman correlation between true and posterior offense effects is {rho:.3f} "
        "(expected > 0.5). The model may not be recovering ground-truth structure."
    )


def test_extract_effects_schema(synthetic_data):
    """extract_effects should return DataFrames with the expected columns."""
    game_data, player_data = synthetic_data
    model_obj = HierarchicalScoringModel()
    model = model_obj.build_model(game_data, player_data)
    trace = model_obj.fit(model, draws=100, tune=100, chains=2, target_accept=0.85)

    effects = model_obj.extract_effects(trace)

    for key in ["team_offense", "team_defense"]:
        assert key in effects
        for col in ["team", "mean", "sd", "hdi_3%", "hdi_97%"]:
            assert col in effects[key].columns, f"Missing column '{col}' in {key}"

    assert "player_effects" in effects
    for col in ["player_id", "mean", "sd"]:
        assert col in effects["player_effects"].columns

    assert "coefficients" in effects
    assert len(effects["coefficients"]) > 0
