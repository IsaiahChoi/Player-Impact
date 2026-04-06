"""Tests for the Monte Carlo game simulator.

Uses a mock ``az.InferenceData`` trace with known (fixed) parameters to
verify that simulated point distributions have the correct expected values.
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import numpy as np
import pytest
import xarray as xr

from src.simulation.game_simulator import BayesianGameSimulator


# ---------------------------------------------------------------------------
# Mock trace factory
# ---------------------------------------------------------------------------


def _make_mock_trace(
    n_chains: int = 2,
    n_draws: int = 500,
    intercept: float = math.log(22.0),
    off_val: float = 0.15,
    def_val: float = -0.10,
    player_effect_val: float = 0.0,
    alpha_nb: float = 5.0,
) -> MagicMock:
    """Build a mock ``az.InferenceData`` with deterministic posterior values.

    All parameter arrays are filled with a constant (or small constant), so
    that the simulated game has a predictable expected score.

    Args:
        n_chains: Number of chains.
        n_draws: Draws per chain.
        intercept: Fixed intercept value (log scale).
        off_val: Fixed offensive effect for team 0.
        def_val: Fixed defensive effect for team 0.
        player_effect_val: Fixed player effect value.
        alpha_nb: Negative-binomial dispersion parameter.

    Returns:
        Mock ``InferenceData`` object with a ``posterior`` attribute.
    """
    n_teams = 2
    n_players = 5

    def _arr(value: float, *extra_dims: int) -> xr.DataArray:
        shape = (n_chains, n_draws) + extra_dims
        data = np.full(shape, value, dtype=np.float32)
        dims = ["chain", "draw"] + [f"dim_{i}" for i in range(len(extra_dims))]
        return xr.DataArray(data, dims=dims)

    posterior = MagicMock()
    posterior.__getitem__ = lambda self, key: {
        "intercept": _arr(intercept),
        "off": _arr(off_val, n_teams),
        "def_": _arr(def_val, n_teams),
        "player_effect": _arr(player_effect_val, n_players),
        "alpha_nb": _arr(alpha_nb),
        "beta_rest": _arr(0.0),
        "beta_fatigue": _arr(0.0),
        "beta_home": _arr(0.1),
    }[key]

    posterior.__contains__ = lambda self, key: key in [
        "intercept", "off", "def_", "player_effect", "alpha_nb",
        "beta_rest", "beta_fatigue", "beta_home",
    ]

    # Set up .values attribute on each item
    for k, v in {
        "intercept": _arr(intercept),
        "off": _arr(off_val, n_teams),
        "def_": _arr(def_val, n_teams),
        "player_effect": _arr(player_effect_val, n_players),
        "alpha_nb": _arr(alpha_nb),
        "beta_rest": _arr(0.0),
        "beta_fatigue": _arr(0.0),
        "beta_home": _arr(0.1),
    }.items():
        getattr(posterior, k, None)

    # We need posterior[key].values to return numpy arrays
    posterior_data = {
        "intercept": np.full((n_chains, n_draws), intercept, dtype=np.float32),
        "off": np.full((n_chains, n_draws, n_teams), off_val, dtype=np.float32),
        "def_": np.full((n_chains, n_draws, n_teams), def_val, dtype=np.float32),
        "player_effect": np.full((n_chains, n_draws, n_players), player_effect_val, dtype=np.float32),
        "alpha_nb": np.full((n_chains, n_draws), alpha_nb, dtype=np.float32),
        "beta_rest": np.zeros((n_chains, n_draws), dtype=np.float32),
        "beta_fatigue": np.zeros((n_chains, n_draws), dtype=np.float32),
        "beta_home": np.full((n_chains, n_draws), 0.1, dtype=np.float32),
    }

    class _PosteriorProxy:
        def __getitem__(self, key):
            class _DataArray:
                def __init__(self, arr):
                    self.values = arr
                    self.shape = arr.shape
            return _DataArray(posterior_data[key])

    trace = MagicMock()
    trace.posterior = _PosteriorProxy()
    return trace


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_simulate_game_returns_expected_keys():
    """simulate_game should return a dict with all required keys."""
    trace = _make_mock_trace()
    team_idx = {"HomeTeam": 0, "AwayTeam": 1}
    player_idx = {f"P{i}": i for i in range(5)}
    sim = BayesianGameSimulator(trace, team_idx, player_idx)

    result = sim.simulate_game(
        home_team="HomeTeam",
        away_team="AwayTeam",
        home_lineup=["P0", "P1"],
        away_lineup=["P2", "P3"],
        n_sims=1000,
        seed=0,
    )

    expected_keys = {
        "home_points_dist", "away_points_dist",
        "home_win_prob", "away_win_prob", "tie_prob",
        "spread_dist", "total_dist",
        "spread_mean", "total_mean",
    }
    assert expected_keys == set(result.keys()), (
        f"Missing keys: {expected_keys - set(result.keys())}"
    )


def test_simulate_game_mean_points_close_to_expected():
    """Simulated mean points should be within 3 of exp(intercept + off - def + beta_home)."""
    intercept = math.log(22.0)
    off_val = 0.15
    def_val = -0.10  # home team defence
    beta_home = 0.1

    # Expected home log_mu = intercept + off[0] + def_[1] + beta_home * 1
    # With off_val=0.15 for both teams and def_val=-0.10 for both:
    expected_log_mu_home = intercept + off_val + def_val + beta_home
    expected_mu_home = math.exp(expected_log_mu_home)

    trace = _make_mock_trace(intercept=intercept, off_val=off_val, def_val=def_val, alpha_nb=5.0)
    team_idx = {"HomeTeam": 0, "AwayTeam": 1}
    player_idx = {f"P{i}": i for i in range(5)}
    sim = BayesianGameSimulator(trace, team_idx, player_idx)

    result = sim.simulate_game(
        home_team="HomeTeam",
        away_team="AwayTeam",
        home_lineup=[],
        away_lineup=[],
        n_sims=10_000,
        seed=42,
    )

    simulated_mean = result["home_points_dist"].mean()
    assert abs(simulated_mean - expected_mu_home) < 3.0, (
        f"Simulated mean {simulated_mean:.2f} is more than 3 pts from expected {expected_mu_home:.2f}."
    )


def test_win_probs_sum_to_one():
    """home_win_prob + away_win_prob + tie_prob should equal 1.0."""
    trace = _make_mock_trace()
    team_idx = {"HomeTeam": 0, "AwayTeam": 1}
    player_idx = {}
    sim = BayesianGameSimulator(trace, team_idx, player_idx)

    result = sim.simulate_game(
        home_team="HomeTeam",
        away_team="AwayTeam",
        home_lineup=[],
        away_lineup=[],
        n_sims=2000,
        seed=1,
    )

    total = result["home_win_prob"] + result["away_win_prob"] + result["tie_prob"]
    assert abs(total - 1.0) < 1e-6, f"Win probs sum to {total:.6f}, not 1.0."


def test_unknown_team_raises_key_error():
    """Passing an unknown team name should raise a KeyError."""
    trace = _make_mock_trace()
    sim = BayesianGameSimulator(trace, {"HomeTeam": 0}, {})

    with pytest.raises(KeyError, match="AwayTeam"):
        sim.simulate_game(
            home_team="HomeTeam",
            away_team="AwayTeam",
            home_lineup=[],
            away_lineup=[],
            n_sims=100,
        )
