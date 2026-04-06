"""Tests for the mispricing detection module.

Verifies:

1. A game where the model disagrees with the market by > threshold is flagged.
2. A game where model and market agree is not flagged.
3. The output DataFrame has the correct schema.
4. implied_distributions functions return correct values.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.market_comparison.implied_distributions import (
    moneyline_to_prob,
    spread_to_implied_probs,
    total_to_implied_distribution,
)
from src.market_comparison.mispricing_detector import detect_mispricings


# ---------------------------------------------------------------------------
# implied_distributions tests
# ---------------------------------------------------------------------------


def test_moneyline_to_prob_favourite():
    """ML of -150 should give exactly 0.6 implied probability."""
    assert math.isclose(moneyline_to_prob(-150), 0.6, rel_tol=1e-4)


def test_moneyline_to_prob_underdog():
    """ML of +100 should give 0.5 implied probability."""
    assert math.isclose(moneyline_to_prob(100), 0.5, rel_tol=1e-4)


def test_moneyline_to_prob_zero_raises():
    """ML of 0 is undefined and should raise ValueError."""
    with pytest.raises(ValueError, match="Moneyline of 0 is undefined"):
        moneyline_to_prob(0)


def test_spread_to_implied_probs_home_favoured():
    """Home favoured by 7 (spread=-7) should give P(home wins) > 0.6."""
    probs = spread_to_implied_probs(spread=-7.0, total=45.0)
    assert probs["home_win_prob"] > 0.6, (
        f"Expected home_win_prob > 0.6 for -7 spread, got {probs['home_win_prob']}"
    )
    assert probs["away_win_prob"] < 0.4


def test_spread_to_implied_probs_even():
    """Spread of 0 should give home_win_prob close to 0.5."""
    probs = spread_to_implied_probs(spread=0.0, total=45.0)
    assert abs(probs["home_win_prob"] - 0.5) < 0.05


def test_spread_to_implied_probs_has_required_keys():
    """Output must contain all required keys."""
    probs = spread_to_implied_probs(-3.0, 47.5)
    for key in ["home_win_prob", "away_win_prob", "tie_prob", "home_cover_prob_at_spread"]:
        assert key in probs, f"Missing key: {key}"


def test_total_to_implied_distribution_over_prob():
    """Over probability should be approximately 0.5 for a line on the mean."""
    dist = total_to_implied_distribution(47.5, std=10.0)
    assert abs(dist["over_prob"] - 0.5) < 0.02


def test_total_to_implied_distribution_p_over_x():
    """P(score > X) should be monotonically decreasing in X."""
    dist = total_to_implied_distribution(47.5)
    p_over = dist["p_over_X"]
    xs = sorted(p_over.keys())
    probs_ordered = [p_over[x] for x in xs]
    assert all(
        a >= b for a, b in zip(probs_ordered, probs_ordered[1:])
    ), "P(over X) should be non-increasing in X."


# ---------------------------------------------------------------------------
# detect_mispricings tests
# ---------------------------------------------------------------------------


def _make_model_outputs(
    game_id: str = "GAME_001",
    home_team: str = "KC",
    away_team: str = "SF",
    model_spread_mean: float = -7.0,
    model_spread_std: float = 10.0,
    model_total_mean: float = 50.0,
    model_total_std: float = 12.0,
    model_home_win_prob: float = 0.65,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "game_id": game_id,
                "home_team": home_team,
                "away_team": away_team,
                "model_spread_mean": model_spread_mean,
                "model_spread_std": model_spread_std,
                "model_total_mean": model_total_mean,
                "model_total_std": model_total_std,
                "model_home_win_prob": model_home_win_prob,
            }
        ]
    )


def _make_market_lines(
    game_id: str = "GAME_001",
    home_team: str = "KC",
    away_team: str = "SF",
    home_spread: float = -3.5,
    total: float = 48.0,
    home_moneyline: int = -175,
    away_moneyline: int = 150,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "game_id": game_id,
                "home_team": home_team,
                "away_team": away_team,
                "home_spread": home_spread,
                "total": total,
                "home_moneyline": home_moneyline,
                "away_moneyline": away_moneyline,
            }
        ]
    )


def test_large_discrepancy_is_flagged():
    """Model home_win_prob=0.65 vs market implying ~0.55 → prob_edge > 0.04 → mispriced."""
    # Market: -175 ML → prob ≈ 0.636; home spread -3.5 → prob ≈ 0.60
    # Model: home_win_prob = 0.65, spread_mean = -7.0 (vs market -3.5 → edge = -3.5)
    model_out = _make_model_outputs(
        model_home_win_prob=0.65,
        model_spread_mean=-7.0,   # model favours home by 7
    )
    market = _make_market_lines(
        home_spread=-3.5,         # market favours home by only 3.5
        home_moneyline=-150,      # market ML → P ≈ 0.60
        away_moneyline=130,
    )

    result = detect_mispricings(
        model_out, market,
        threshold_spread=1.5,
        threshold_total=2.0,
        threshold_prob=0.04,
    )

    assert len(result) == 1, "Expected exactly one game in output."
    assert result.iloc[0]["is_mispriced"], (
        f"Expected game to be flagged: spread_edge={result.iloc[0]['spread_edge']:.2f}, "
        f"prob_edge={result.iloc[0]['prob_edge']:.3f}"
    )


def test_small_discrepancy_not_flagged():
    """Model within 1 pt of spread, 1 pt of total, 2% of prob → not mispriced."""
    model_out = _make_model_outputs(
        model_spread_mean=-3.0,   # market is -3.5 → edge = 0.5 < 1.5
        model_total_mean=48.5,    # market is 48.0 → edge = 0.5 < 2.0
        model_home_win_prob=0.58, # market ML -150 → ~0.60 → edge = -0.02 < 0.04
    )
    market = _make_market_lines(home_spread=-3.5, total=48.0, home_moneyline=-150, away_moneyline=130)

    result = detect_mispricings(
        model_out, market,
        threshold_spread=1.5,
        threshold_total=2.0,
        threshold_prob=0.04,
    )

    assert len(result) == 1
    assert not result.iloc[0]["is_mispriced"], (
        "Expected game NOT to be flagged given small discrepancy."
    )


def test_output_schema():
    """Output DataFrame must have all required columns."""
    model_out = _make_model_outputs()
    market = _make_market_lines()
    result = detect_mispricings(model_out, market)

    required_cols = [
        "game_id", "home_team", "away_team",
        "model_spread", "market_spread", "spread_edge",
        "model_total", "market_total", "total_edge",
        "model_home_win_prob", "market_home_win_prob", "prob_edge",
        "is_mispriced", "confidence",
    ]
    for col in required_cols:
        assert col in result.columns, f"Missing column: {col}"


def test_no_matching_games_returns_empty():
    """If game_id does not match, output should be empty."""
    model_out = _make_model_outputs(game_id="GAME_001")
    market = _make_market_lines(game_id="GAME_999")
    result = detect_mispricings(model_out, market)
    assert len(result) == 0, "Expected empty DataFrame when no games match."


def test_confidence_in_zero_one():
    """Confidence column should be in [0, 1]."""
    model_out = _make_model_outputs()
    market = _make_market_lines()
    result = detect_mispricings(model_out, market)
    if len(result) > 0:
        assert (result["confidence"] >= 0).all()
        assert (result["confidence"] <= 1).all()
