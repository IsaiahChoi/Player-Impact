"""Tests for the Glicko-2 rating system.

Verifies:

1. A consistently winning team ends up with a higher rating than a consistently
   losing team after 10 games.
2. Rating deviation (phi) decreases as more games are played (uncertainty shrinks).
3. The Illinois volatility algorithm converges to a valid σ′.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.models.glicko2 import Glicko2Rating, Glicko2System


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_10_game_results() -> pd.DataFrame:
    """Create 10 games where 'Winner' always beats 'Loser' (30-10)."""
    rows = []
    for week in range(1, 11):
        rows.append(
            {
                "season": 2023,
                "week": week,
                "team": "Winner",
                "opponent": "Loser",
                "score": 30,
                "opp_score": 10,
            }
        )
        rows.append(
            {
                "season": 2023,
                "week": week,
                "team": "Loser",
                "opponent": "Winner",
                "score": 10,
                "opp_score": 30,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_winner_higher_rating_than_loser():
    """After 10 dominant wins, 'Winner' should have a higher glicko_mu than 'Loser'."""
    system = Glicko2System(tau=0.5)
    results = _build_10_game_results()
    history = system.rate_season(results)

    final = history[history["week"] == 10].set_index("team")

    assert "Winner" in final.index, "Winner team not found in ratings."
    assert "Loser" in final.index, "Loser team not found in ratings."

    winner_mu = final.loc["Winner", "glicko_mu"]
    loser_mu = final.loc["Loser", "glicko_mu"]

    assert winner_mu > loser_mu, (
        f"Expected Winner ({winner_mu:.1f}) > Loser ({loser_mu:.1f}) after 10 dominant wins."
    )


def test_phi_decreases_with_games():
    """Rating deviation (phi) should decrease as more games are played."""
    system = Glicko2System(tau=0.5)
    results = _build_10_game_results()
    history = system.rate_season(results)

    winner_history = history[history["team"] == "Winner"].sort_values("week")
    phi_first = winner_history.iloc[0]["glicko_phi"]
    phi_last = winner_history.iloc[-1]["glicko_phi"]

    assert phi_last < phi_first, (
        f"Expected phi to decrease over time: first={phi_first:.1f}, last={phi_last:.1f}."
    )


def test_initial_rating_is_default():
    """A team with no games should have the default rating and high phi."""
    system = Glicko2System()
    rating = system._get_or_create("NewTeam")
    assert math.isclose(rating.mu, 1500.0, abs_tol=1.0)
    assert math.isclose(rating.phi, 350.0, abs_tol=1.0)
    assert math.isclose(rating.sigma, 0.06, rel_tol=1e-3)


def test_volatility_update_converges():
    """The Illinois algorithm should converge to a finite, positive σ′."""
    system = Glicko2System(tau=0.5)
    player = Glicko2Rating(mu=1500, phi=200, sigma=0.06)
    # Simulate a single strong win
    opponent = Glicko2Rating(mu=1700, phi=150, sigma=0.06)

    new_rating = system._update_rating(player, [opponent], [1.0])

    assert new_rating.sigma > 0, "New volatility must be positive."
    assert new_rating.sigma < 1.0, f"Volatility {new_rating.sigma} seems unreasonably large."
    assert new_rating.mu > player.mu, "Win against stronger opponent should increase rating."


def test_glicko2rating_internal_scale():
    """Internal-scale conversion should round-trip correctly."""
    r = Glicko2Rating(mu=1600, phi=200, sigma=0.06)
    # Internal mu = (1600 - 1500) / 173.7178 ≈ 0.5755
    assert abs(r.mu_internal - (100 / 173.7178)) < 1e-4
    # Internal phi = 200 / 173.7178 ≈ 1.151
    assert abs(r.phi_internal - (200 / 173.7178)) < 1e-4

    # Round-trip
    r2 = Glicko2Rating.from_internal(r.mu_internal, r.phi_internal, r.sigma)
    assert abs(r2.mu - r.mu) < 0.01
    assert abs(r2.phi - r.phi) < 0.01


def test_rate_players_returns_expected_columns():
    """rate_players should return required columns."""
    system = Glicko2System()
    data = pd.DataFrame(
        {
            "player_id": ["A", "B", "C"],
            "player_name": ["Alice", "Bob", "Carol"],
            "game_id": ["G1", "G1", "G1"],
            "season": [2023, 2023, 2023],
            "week": [1, 1, 1],
            "epa_per_dropback": [0.3, -0.2, 0.1],
        }
    )
    result = system.rate_players(data)
    required_cols = {"player_id", "season", "week", "glicko_mu", "glicko_phi", "glicko_sigma"}
    missing = required_cols - set(result.columns)
    assert not missing, f"Missing columns in rate_players output: {missing}"
    assert len(result) == 3
