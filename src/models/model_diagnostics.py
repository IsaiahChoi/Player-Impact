"""Convergence checks and posterior predictive assessments for the
Bayesian hierarchical scoring model.

Provides two public functions:

* :func:`run_diagnostics` — summary statistics covering R̂, effective sample
  size, and divergence counts.
* :func:`posterior_predictive_check` — visual calibration plot comparing
  observed scores against the posterior predictive distribution.
"""

from __future__ import annotations

import logging
from typing import Any

import arviz as az
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm

logger = logging.getLogger(__name__)

# R-hat threshold above which we flag a convergence problem
_RHAT_THRESHOLD: float = 1.01
# ESS threshold below which we flag insufficient samples
_ESS_THRESHOLD: int = 400


def run_diagnostics(trace: az.InferenceData) -> dict[str, Any]:
    """Compute MCMC convergence diagnostics for an ArviZ InferenceData object.

    Checks:

    * **R̂** (Gelman-Rubin statistic) — values > 1.01 indicate
      non-convergence.
    * **ESS bulk / tail** — effective sample size for bulk and tail quantiles.
      Values < 400 indicate insufficient mixing.
    * **Divergences** — count of NUTS divergent transitions; any divergence
      suggests the sampler explored a difficult geometry.

    Args:
        trace: ``az.InferenceData`` containing posterior samples (and
               optionally ``sample_stats`` for divergence counts).

    Returns:
        Dictionary with keys:

        * ``"rhat"`` — ``DataFrame`` (variable, rhat).
        * ``"ess_bulk"`` — ``DataFrame`` (variable, ess_bulk).
        * ``"ess_tail"`` — ``DataFrame`` (variable, ess_tail).
        * ``"n_divergences"`` — int.
        * ``"rhat_violations"`` — list of variable names with R̂ > 1.01.
        * ``"ess_violations"`` — list of variable names with ESS < 400.
        * ``"passed"`` — bool; True if no violations and zero divergences.
        * ``"summary"`` — full ArviZ summary ``DataFrame``.
    """
    logger.info("Running MCMC diagnostics...")
    summary: pd.DataFrame = az.summary(trace, round_to=4)

    rhat_col = "r_hat" if "r_hat" in summary.columns else None
    ess_bulk_col = "ess_bulk" if "ess_bulk" in summary.columns else None
    ess_tail_col = "ess_tail" if "ess_tail" in summary.columns else None

    rhat_df = pd.DataFrame()
    ess_bulk_df = pd.DataFrame()
    ess_tail_df = pd.DataFrame()
    rhat_violations: list[str] = []
    ess_violations: list[str] = []

    if rhat_col:
        rhat_df = summary[[rhat_col]].rename(columns={rhat_col: "rhat"}).reset_index()
        rhat_df.columns = ["variable", "rhat"]
        rhat_violations = rhat_df.loc[
            rhat_df["rhat"] > _RHAT_THRESHOLD, "variable"
        ].tolist()
        if rhat_violations:
            logger.warning(
                "R-hat > %.2f for %d variables: %s",
                _RHAT_THRESHOLD, len(rhat_violations), rhat_violations[:5],
            )
        else:
            logger.info("All R-hat values within threshold (≤ %.2f).", _RHAT_THRESHOLD)

    if ess_bulk_col:
        ess_bulk_df = summary[[ess_bulk_col]].rename(columns={ess_bulk_col: "ess_bulk"}).reset_index()
        ess_bulk_df.columns = ["variable", "ess_bulk"]
        ess_violations = ess_bulk_df.loc[
            ess_bulk_df["ess_bulk"] < _ESS_THRESHOLD, "variable"
        ].tolist()
        if ess_violations:
            logger.warning(
                "ESS bulk < %d for %d variables: %s",
                _ESS_THRESHOLD, len(ess_violations), ess_violations[:5],
            )

    if ess_tail_col:
        ess_tail_df = summary[[ess_tail_col]].rename(columns={ess_tail_col: "ess_tail"}).reset_index()
        ess_tail_df.columns = ["variable", "ess_tail"]

    # Divergences
    n_divergences = 0
    if hasattr(trace, "sample_stats") and "diverging" in trace.sample_stats:
        n_divergences = int(trace.sample_stats["diverging"].values.sum())
    if n_divergences > 0:
        logger.warning("Detected %d divergent transitions.", n_divergences)
    else:
        logger.info("No divergent transitions detected.")

    passed = (
        len(rhat_violations) == 0
        and len(ess_violations) == 0
        and n_divergences == 0
    )

    return {
        "rhat": rhat_df,
        "ess_bulk": ess_bulk_df,
        "ess_tail": ess_tail_df,
        "n_divergences": n_divergences,
        "rhat_violations": rhat_violations,
        "ess_violations": ess_violations,
        "passed": passed,
        "summary": summary,
    }


def posterior_predictive_check(
    model: pm.Model,
    trace: az.InferenceData,
    observed_points: np.ndarray,
    n_samples: int = 500,
    random_seed: int = 42,
) -> matplotlib.figure.Figure:
    """Draw posterior predictive samples and compare to observed scoring.

    Produces a two-panel figure:

    * **Left** — histogram overlay of observed vs posterior predictive
      distribution of points scored per game-team.
    * **Right** — coverage calibration: empirical coverage of 50% and 90%
      posterior predictive intervals, with a reference diagonal.

    Also logs the mean absolute error (MAE) and calibration fractions.

    Args:
        model: Compiled ``pm.Model``.
        trace: ``InferenceData`` returned by sampling.
        observed_points: 1-D integer array of actual points scored per
                         (game, team) observation.
        n_samples: Number of posterior predictive samples to draw.
        random_seed: NumPy random seed for reproducibility.

    Returns:
        ``matplotlib.figure.Figure`` with the two-panel diagnostic plot.
    """
    logger.info("Running posterior predictive check (%d samples).", n_samples)

    with model:
        ppc: az.InferenceData = pm.sample_posterior_predictive(
            trace,
            random_seed=random_seed,
            progressbar=False,
        )

    # Points predictions: shape (chains, draws, n_obs) or (1, n_samples, n_obs)
    if "points" in ppc.posterior_predictive:
        pp_samples = ppc.posterior_predictive["points"].values
    else:
        # Fallback if key name differs
        key = list(ppc.posterior_predictive.data_vars)[0]
        pp_samples = ppc.posterior_predictive[key].values

    # Flatten to (total_draws, n_obs)
    if pp_samples.ndim == 3:
        pp_flat = pp_samples.reshape(-1, pp_samples.shape[-1])
    else:
        pp_flat = pp_samples

    # Subsample for efficiency
    rng = np.random.default_rng(random_seed)
    idx = rng.choice(len(pp_flat), size=min(n_samples, len(pp_flat)), replace=False)
    pp_flat = pp_flat[idx]

    # Posterior predictive means per observation
    pp_mean = pp_flat.mean(axis=0)
    mae = float(np.mean(np.abs(pp_mean - observed_points)))

    # Calibration: fraction of observed within 50% and 90% PI
    lo_50 = np.percentile(pp_flat, 25, axis=0)
    hi_50 = np.percentile(pp_flat, 75, axis=0)
    lo_90 = np.percentile(pp_flat, 5, axis=0)
    hi_90 = np.percentile(pp_flat, 95, axis=0)
    coverage_50 = float(np.mean((observed_points >= lo_50) & (observed_points <= hi_50)))
    coverage_90 = float(np.mean((observed_points >= lo_90) & (observed_points <= hi_90)))

    logger.info("PPC MAE: %.2f | Coverage 50%%: %.1f%% | Coverage 90%%: %.1f%%",
                mae, coverage_50 * 100, coverage_90 * 100)

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Posterior Predictive Check — NFL Scoring Model", fontsize=13)

    # Panel 1: distribution overlay
    ax1 = axes[0]
    pp_all = pp_flat.ravel()
    bins = np.arange(0, max(pp_all.max(), observed_points.max()) + 5, 3)
    ax1.hist(observed_points, bins=bins, alpha=0.6, label="Observed", color="steelblue", density=True)
    ax1.hist(pp_all, bins=bins, alpha=0.4, label="PPC", color="orange", density=True)
    ax1.set_xlabel("Points Scored")
    ax1.set_ylabel("Density")
    ax1.set_title(f"Score Distribution (MAE = {mae:.2f})")
    ax1.legend()

    # Panel 2: calibration
    ax2 = axes[1]
    nominal = [0.5, 0.9]
    empirical = [coverage_50, coverage_90]
    ax2.plot([0, 1], [0, 1], "k--", label="Ideal")
    ax2.scatter(nominal, empirical, s=120, zorder=5, label="Empirical coverage")
    for nom, emp in zip(nominal, empirical):
        ax2.annotate(f"{emp:.2f}", xy=(nom, emp), xytext=(nom + 0.02, emp - 0.03), fontsize=10)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("Nominal Coverage")
    ax2.set_ylabel("Empirical Coverage")
    ax2.set_title("Calibration")
    ax2.legend()

    plt.tight_layout()
    return fig
