"""Simulation subpackage: Monte Carlo game outcome simulator.

Imports are lazy to avoid failing when ArviZ/PyMC are not installed.
"""

__all__ = ["BayesianGameSimulator"]


def __getattr__(name: str):
    """Lazy import of BayesianGameSimulator."""
    if name == "BayesianGameSimulator":
        from .game_simulator import BayesianGameSimulator  # noqa: PLC0415
        return BayesianGameSimulator
    raise AttributeError(f"module 'src.simulation' has no attribute {name!r}")
