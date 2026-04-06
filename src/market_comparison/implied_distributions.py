"""Convert betting market lines into implied probability distributions.

Provides three utility functions:

* :func:`spread_to_implied_probs` — spread + total → win probabilities.
* :func:`total_to_implied_distribution` — over/under → score distribution.
* :func:`moneyline_to_prob` — American moneyline → implied probability.

All functions treat the spread from the home team's perspective: a negative
spread means the home team is favoured (they give points).

Market efficiency assumption: we work with raw implied probabilities
(including the bookmaker's vig).  For vig-free probabilities, pass the
returned ``home_win_prob`` and ``away_win_prob`` through a simple
normalisation:

    ``vig_free_p = p / (p_home + p_away)``
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)

# Approximate σ for NFL game margin distribution (points)
_DEFAULT_MARGIN_STD: float = 13.5
# Approximate σ for NFL combined scoring distribution (points)
_DEFAULT_TOTAL_STD: float = 10.0


def spread_to_implied_probs(
    spread: float,
    total: float,
    std: float = _DEFAULT_MARGIN_STD,
) -> dict[str, Any]:
    """Convert a point spread and total into implied game probabilities.

    Assumes the final margin (home − away) follows ``N(−spread, std²)``
    where ``spread`` is the home-team spread (negative = home favoured,
    e.g. spread = −6.5 means home gives 6.5 points).

    Convention note: bookmakers typically list the *home spread* as the
    number of points the home team gives away.  A spread of −6.5 means
    the home team is favoured by 6.5 points.  This function converts that
    to P(home wins outright) using a Gaussian approximation.

    Args:
        spread: Home team point spread (negative = home favoured).
        total: Game total (over/under).
        std: Standard deviation of the margin distribution (default 13.5 pts,
             calibrated to NFL historical data).

    Returns:
        Dictionary with keys:

        * ``"home_win_prob"`` — float.
        * ``"away_win_prob"`` — float.
        * ``"tie_prob"`` — approximated as ~2 % for NFL (discrete distribution
          effect; set to 0.02 and renormalise).
        * ``"home_cover_prob_at_spread"`` — P(home margin > spread), ≈ 0.5 by
          construction (should be close to 0.5 for an efficient market line).
        * ``"spread"`` — echo of input.
        * ``"total"`` — echo of input.
        * ``"margin_std"`` — σ used in calculation.

    Example:
        >>> probs = spread_to_implied_probs(-7.0, 45.5)
        >>> probs["home_win_prob"] > 0.6
        True
    """
    # P(home wins) = P(margin > 0) = P(N(-spread, std²) > 0) = Φ(spread/std)
    # Wait — if spread = -7 (home favoured by 7), then market expects home to win,
    # so P(home wins) should be > 0.5.
    # Margin ~ N(-spread, std²) → margin = home_score - away_score
    # spread convention: home_spread is positive when home gives points (home favoured).
    # We'll use: expected_margin = -spread  (home favoured → negative spread → positive exp margin)
    expected_margin = -spread
    home_win_prob_raw = float(stats.norm.cdf(expected_margin / std))
    away_win_prob_raw = 1.0 - home_win_prob_raw

    # NFL ties are rare (~1.5 %) — approximate from the distribution
    tie_prob = float(stats.norm.pdf(0, loc=expected_margin, scale=std) * 1.0)
    tie_prob = min(tie_prob, 0.02)  # cap at 2 %

    # Renormalise
    total_prob = home_win_prob_raw + away_win_prob_raw
    home_win_prob = home_win_prob_raw / total_prob
    away_win_prob = away_win_prob_raw / total_prob

    # P(home covers the spread) = P(margin > -spread) ≈ 0.5 if efficient market
    home_cover_prob = float(stats.norm.sf(-spread, loc=expected_margin, scale=std))

    return {
        "home_win_prob": round(home_win_prob, 4),
        "away_win_prob": round(away_win_prob, 4),
        "tie_prob": round(tie_prob, 4),
        "home_cover_prob_at_spread": round(home_cover_prob, 4),
        "spread": spread,
        "total": total,
        "margin_std": std,
    }


def total_to_implied_distribution(
    total: float,
    std: float = _DEFAULT_TOTAL_STD,
) -> dict[str, Any]:
    """Model the combined score distribution implied by an over/under line.

    Assumes combined score ~ ``N(total, std²)``.

    Args:
        total: The over/under total (e.g. 47.5).
        std: Standard deviation of combined score (default 10 pts).

    Returns:
        Dictionary with keys:

        * ``"over_prob"`` — P(combined score > total) ≈ 0.5.
        * ``"expected_total"`` — echo of ``total``.
        * ``"std"`` — echo of ``std``.
        * ``"p_over_X"`` — dict mapping integer totals
          ``range(int(total) - 20, int(total) + 21)`` → P(combined > X).

    Example:
        >>> dist = total_to_implied_distribution(47.5)
        >>> 0.48 < dist["over_prob"] < 0.52
        True
    """
    over_prob = float(stats.norm.sf(total, loc=total, scale=std))

    lo = max(0, int(total) - 20)
    hi = int(total) + 21
    p_over_x = {
        x: round(float(stats.norm.sf(x, loc=total, scale=std)), 4)
        for x in range(lo, hi)
    }

    return {
        "over_prob": round(over_prob, 4),
        "expected_total": total,
        "std": std,
        "p_over_X": p_over_x,
    }


def moneyline_to_prob(ml: int, remove_vig: bool = False) -> float:
    """Convert an American moneyline to an implied win probability.

    Args:
        ml: American moneyline integer (e.g. -150, +130).
        remove_vig: If True, returned probability is vig-free (requires
                    access to the companion line to normalise; this flag
                    is a placeholder for callers who do the normalisation
                    themselves and pass already-vig-adjusted probabilities).
                    Currently this parameter is accepted but has no effect —
                    callers should normalise ``home_prob + away_prob`` to 1.

    Returns:
        Implied win probability in (0, 1).

    Raises:
        ValueError: If ``ml == 0`` (undefined) or probability would be
                    outside (0, 1).

    Example:
        >>> round(moneyline_to_prob(-150), 4)
        0.6
    """
    if ml == 0:
        raise ValueError("Moneyline of 0 is undefined.")
    if ml < 0:
        prob = abs(ml) / (abs(ml) + 100.0)
    else:
        prob = 100.0 / (ml + 100.0)

    if not (0.0 < prob < 1.0):
        raise ValueError(f"Computed probability {prob} is out of range for ml={ml}.")

    return round(prob, 6)
