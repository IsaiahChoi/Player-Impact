"""Models subpackage: hierarchical scoring, Glicko-2, and diagnostics.

Imports are lazy to avoid hard-failing when optional heavy dependencies
(PyMC, ArviZ) are not installed in lightweight environments.
"""

__all__ = [
    "HierarchicalScoringModel",
    "Glicko2Rating",
    "Glicko2System",
    "run_diagnostics",
    "posterior_predictive_check",
]


def __getattr__(name: str):  # noqa: D401
    """Lazy import heavy dependencies only when accessed."""
    if name == "HierarchicalScoringModel":
        from .hierarchical_scoring import HierarchicalScoringModel  # noqa: PLC0415
        return HierarchicalScoringModel
    if name in ("Glicko2Rating", "Glicko2System"):
        from . import glicko2  # noqa: PLC0415
        return getattr(glicko2, name)
    if name in ("run_diagnostics", "posterior_predictive_check"):
        from . import model_diagnostics  # noqa: PLC0415
        return getattr(model_diagnostics, name)
    raise AttributeError(f"module 'src.models' has no attribute {name!r}")
