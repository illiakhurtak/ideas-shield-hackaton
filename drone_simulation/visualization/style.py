"""Shared plot styling: one fixed role -> colour/marker mapping.

Colours are the first slots of a validated categorical palette; every role
also carries a distinct marker or line style so identity never relies on
colour alone.
"""

from __future__ import annotations

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#d9d9d9"

TRUTH = {"color": "#257de0", "linestyle": "-", "linewidth": 2.0, "label": "Ground truth"}
DETECTIONS = {"color": "#f47230", "marker": "x", "s": 12, "linewidths": 0.9, "alpha": 0.75, "label": "Radar detections"}
ESTIMATE = {"color": "#00b894", "linestyle": "--", "linewidth": 2.0, "label": "KF estimate"}
INTERCEPTOR = {"color": "#6a4ce2", "linestyle": "-", "linewidth": 2.0, "label": "Interceptor (PN)"}
INTERCEPT_POINT = {"color": "#6a4ce2", "marker": "*", "s": 200, "label": "Intercept"}
INTERCEPTOR_LAUNCH = {"color": TEXT_PRIMARY, "marker": "v", "s": 90, "label": "Interceptor launch"}
RADAR = {"color": TEXT_PRIMARY, "marker": "^", "s": 90, "label": "Radar"}

# Per-axis colours for component plots (E, N, U) - fixed order.
AXIS_COLORS = ("#257de0", "#f47230", "#00b894")
AXIS_NAMES = ("East", "North", "Up")


def apply_rcparams() -> None:
    """Recessive axes/grid and neutral text for every figure."""
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
