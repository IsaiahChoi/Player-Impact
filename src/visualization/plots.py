"""Visualization functions for model outputs.

Provides five plot routines:

1. :func:`plot_team_effects` — dot-and-whisker plot of team offense/defense.
2. :func:`plot_player_effects` — top/bottom N players by posterior mean.
3. :func:`plot_glicko_trajectories` — Glicko-2 rating over time.
4. :func:`plot_game_simulation` — 2×2 panel of simulation distributions.
5. :func:`plot_mispricing_summary` — scatter plot of model vs market edges.
"""

from __future__ import annotations

import logging
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Default style
_STYLE = "seaborn-v0_8-whitegrid"
_DPI = 150


def _set_style() -> None:
    """Apply a consistent matplotlib style."""
    try:
        plt.style.use(_STYLE)
    except OSError:
        plt.style.use("seaborn-whitegrid")


# ---------------------------------------------------------------------------
# 1. Team effects
# ---------------------------------------------------------------------------


def plot_team_effects(effects_dict: dict[str, Any]) -> matplotlib.figure.Figure:
    """Horizontal dot-and-whisker plot of team offensive and defensive effects.

    Args:
        effects_dict: Dictionary returned by
            :meth:`~src.models.hierarchical_scoring.HierarchicalScoringModel.extract_effects`.
            Must contain keys ``"team_offense"`` and ``"team_defense"``, each
            a ``DataFrame`` with columns ``[team, mean, sd, hdi_3%, hdi_97%]``.

    Returns:
        ``matplotlib.figure.Figure`` with two side-by-side panels.
    """
    _set_style()
    fig, axes = plt.subplots(1, 2, figsize=(16, max(6, len(effects_dict["team_offense"]) * 0.35)))
    fig.suptitle("Bayesian Team Effects — Posterior Means with 94% HDI", fontsize=14, y=1.01)

    for ax, key, title, ascending in [
        (axes[0], "team_offense", "Offensive Effect", False),
        (axes[1], "team_defense", "Defensive Effect (higher = better defence)", True),
    ]:
        df: pd.DataFrame = effects_dict[key].sort_values("mean", ascending=ascending)
        y = np.arange(len(df))
        err_lo = df["mean"].values - df["hdi_3%"].values
        err_hi = df["hdi_97%"].values - df["mean"].values

        ax.errorbar(
            df["mean"].values, y,
            xerr=[err_lo, err_hi],
            fmt="o",
            markersize=6,
            capsize=3,
            linewidth=1.2,
            color="steelblue",
            ecolor="steelblue",
            alpha=0.85,
        )
        ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(df["team"].values, fontsize=8)
        ax.set_xlabel("Log-scale effect (standardised)", fontsize=9)
        ax.set_title(title, fontsize=11)

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Player effects
# ---------------------------------------------------------------------------


def plot_player_effects(
    player_effects: pd.DataFrame,
    top_n: int = 30,
) -> matplotlib.figure.Figure:
    """Show top-N and bottom-N players by posterior mean player effect.

    Args:
        player_effects: ``DataFrame`` with columns
            ``[player_id, player_name, mean, sd, hdi_3%, hdi_97%]``.
        top_n: Number of players to show at the top and bottom.  If the
               DataFrame has fewer than ``2 * top_n`` rows, all rows are shown.

    Returns:
        ``matplotlib.figure.Figure``.
    """
    _set_style()
    df = player_effects.sort_values("mean", ascending=False).reset_index(drop=True)

    if len(df) <= 2 * top_n:
        subset = df
    else:
        top = df.head(top_n)
        bot = df.tail(top_n)
        subset = pd.concat([top, bot], ignore_index=True)

    n = len(subset)
    fig, ax = plt.subplots(figsize=(10, max(6, n * 0.32)))
    y = np.arange(n)
    err_lo = subset["mean"].values - subset["hdi_3%"].values
    err_hi = subset["hdi_97%"].values - subset["mean"].values
    colors = ["forestgreen" if v >= 0 else "firebrick" for v in subset["mean"].values]

    ax.errorbar(
        subset["mean"].values, y,
        xerr=[err_lo, err_hi],
        fmt="none",
        ecolor="lightgray",
        capsize=2,
        linewidth=0.8,
        zorder=2,
    )
    ax.scatter(subset["mean"].values, y, c=colors, s=40, zorder=3)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

    name_col = "player_name" if "player_name" in subset.columns else "player_id"
    labels = subset[name_col].fillna(subset["player_id"]).values
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Player Effect (log-scale, standardised)", fontsize=9)
    ax.set_title(f"Player Effects — Top/Bottom {top_n} by Posterior Mean", fontsize=12)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Glicko-2 trajectories
# ---------------------------------------------------------------------------


def plot_glicko_trajectories(
    glicko_df: pd.DataFrame,
    teams: list[str],
) -> matplotlib.figure.Figure:
    """Line plot of Glicko-2 rating over weeks for selected teams.

    Plots ``glicko_mu`` ± ``glicko_phi`` as a shaded band to convey rating
    uncertainty.

    Args:
        glicko_df: ``DataFrame`` with columns
            ``[season, week, team, glicko_mu, glicko_phi]``.
        teams: List of team names to include.

    Returns:
        ``matplotlib.figure.Figure``.
    """
    _set_style()
    df = glicko_df[glicko_df["team"].isin(teams)].copy()

    # Build a continuous x-axis: week + (season - min_season) * 20
    min_season = int(df["season"].min())
    df["x"] = (df["season"] - min_season) * 20 + df["week"]
    df = df.sort_values(["team", "x"])

    seasons_present = sorted(df["season"].unique())
    palette = sns.color_palette("tab10", len(teams))
    color_map = dict(zip(teams, palette))

    fig, ax = plt.subplots(figsize=(14, 6))

    for team in teams:
        tdf = df[df["team"] == team]
        if tdf.empty:
            continue
        color = color_map[team]
        ax.plot(tdf["x"], tdf["glicko_mu"], label=team, color=color, linewidth=1.8)
        ax.fill_between(
            tdf["x"],
            tdf["glicko_mu"] - tdf["glicko_phi"],
            tdf["glicko_mu"] + tdf["glicko_phi"],
            color=color,
            alpha=0.12,
        )

    # Season separators
    for season in seasons_present[1:]:
        first_week = df[df["season"] == season]["x"].min()
        ax.axvline(first_week, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.text(first_week + 0.3, ax.get_ylim()[0], str(season), fontsize=7, color="gray")

    ax.axhline(1500, color="black", linestyle="--", linewidth=0.7, alpha=0.5, label="Average (1500)")
    ax.set_xlabel("Week (across seasons)", fontsize=10)
    ax.set_ylabel("Glicko-2 Rating", fontsize=10)
    ax.set_title("Glicko-2 Rating Trajectories (± φ band)", fontsize=12)
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Game simulation
# ---------------------------------------------------------------------------


def plot_game_simulation(
    sim_result: dict[str, Any],
    game_label: str,
    market_spread: float | None = None,
    market_total: float | None = None,
) -> matplotlib.figure.Figure:
    """2×2 panel visualising Monte Carlo simulation results for one game.

    Panels:
    1. Home points histogram.
    2. Away points histogram.
    3. Spread distribution with optional market spread line.
    4. Total distribution with optional market total line.

    Args:
        sim_result: Dictionary returned by
            :meth:`~src.simulation.game_simulator.BayesianGameSimulator.simulate_game`.
        game_label: String label for the figure title (e.g. ``"KC @ SF — Week 12"``).
        market_spread: If provided, draws a vertical dashed line on the spread panel.
        market_total: If provided, draws a vertical dashed line on the total panel.

    Returns:
        ``matplotlib.figure.Figure`` with 2×2 subplots.
    """
    _set_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"Game Simulation: {game_label}", fontsize=13)

    home_pts = sim_result["home_points_dist"]
    away_pts = sim_result["away_points_dist"]
    spread_d = sim_result["spread_dist"]
    total_d = sim_result["total_dist"]

    def _hist(ax: plt.Axes, data: np.ndarray, title: str, xlabel: str, color: str) -> None:
        ax.hist(data, bins=40, density=True, alpha=0.8, color=color, edgecolor="white", linewidth=0.3)
        ax.axvline(data.mean(), color="black", linestyle="--", linewidth=1.5, label=f"Mean: {data.mean():.1f}")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.legend(fontsize=8)

    home_label = f"Home (win prob={sim_result['home_win_prob']:.1%})"
    away_label = f"Away (win prob={sim_result['away_win_prob']:.1%})"

    _hist(axes[0, 0], home_pts, f"Home Points — {home_label}", "Points Scored", "steelblue")
    _hist(axes[0, 1], away_pts, f"Away Points — {away_label}", "Points Scored", "darkorange")
    _hist(axes[1, 0], spread_d, "Spread Distribution (Home − Away)", "Points", "mediumseagreen")
    _hist(axes[1, 1], total_d, "Total Distribution (Home + Away)", "Points", "mediumpurple")

    if market_spread is not None:
        axes[1, 0].axvline(
            -market_spread, color="red", linestyle=":", linewidth=1.8,
            label=f"Market spread: {market_spread:+.1f}",
        )
        axes[1, 0].legend(fontsize=8)

    if market_total is not None:
        axes[1, 1].axvline(
            market_total, color="red", linestyle=":", linewidth=1.8,
            label=f"Market O/U: {market_total:.1f}",
        )
        axes[1, 1].legend(fontsize=8)

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Mispricing summary
# ---------------------------------------------------------------------------


def plot_mispricing_summary(mispricings: pd.DataFrame) -> matplotlib.figure.Figure:
    """Scatter plot summarising market mispricings.

    *x*-axis: ``spread_edge`` (model − market spread, positive = model thinks
    home is stronger than market does).
    *y*-axis: ``total_edge`` (model − market total).
    Colour: ``confidence`` (yellow = high confidence → blue = low confidence).
    Size: ``|prob_edge|`` (larger = bigger win-probability discrepancy).
    Mispriced games are highlighted with a red ring.

    Args:
        mispricings: ``DataFrame`` returned by :func:`~src.market_comparison.mispricing_detector.detect_mispricings`.

    Returns:
        ``matplotlib.figure.Figure``.
    """
    _set_style()
    df = mispricings.copy()

    if df.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, "No mispricing data to display.",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)
        return fig

    fig, ax = plt.subplots(figsize=(10, 8))

    sizes = (df["prob_edge"].abs() * 2000).clip(lower=20).values
    scatter = ax.scatter(
        df["spread_edge"],
        df["total_edge"],
        c=df["confidence"],
        s=sizes,
        cmap="YlOrRd",
        alpha=0.75,
        edgecolors="none",
        linewidths=0,
        zorder=3,
    )

    # Highlight mispriced games
    mispriced = df[df["is_mispriced"]]
    if not mispriced.empty:
        ax.scatter(
            mispriced["spread_edge"],
            mispriced["total_edge"],
            s=sizes[mispriced.index] * 1.3,
            facecolors="none",
            edgecolors="red",
            linewidths=1.5,
            zorder=4,
            label="Flagged mispricing",
        )

    # Axes
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

    # Threshold boxes
    for thr in [1.5, -1.5]:
        ax.axvline(thr, color="steelblue", linestyle=":", linewidth=0.7, alpha=0.5)
    for thr in [2.0, -2.0]:
        ax.axhline(thr, color="steelblue", linestyle=":", linewidth=0.7, alpha=0.5)

    cbar = plt.colorbar(scatter, ax=ax, pad=0.01)
    cbar.set_label("Confidence", fontsize=9)

    ax.set_xlabel("Spread Edge (Model − Market, pts)", fontsize=10)
    ax.set_ylabel("Total Edge (Model − Market, pts)", fontsize=10)
    ax.set_title(
        f"Mispricing Detection: {int(mispriced.shape[0])} / {len(df)} Games Flagged",
        fontsize=12,
    )

    if not mispriced.empty:
        ax.legend(fontsize=9, loc="upper left")

    # Annotate top 5 by |spread_edge|
    top5 = df.nlargest(5, "spread_edge", keep="first")
    for _, row in top5.iterrows():
        label = str(row.get("home_team", "")) + " vs " + str(row.get("away_team", ""))
        ax.annotate(
            label[:20],
            xy=(row["spread_edge"], row["total_edge"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=6.5,
            alpha=0.8,
        )

    plt.tight_layout()
    return fig
