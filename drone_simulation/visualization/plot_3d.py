"""3D scene: radar, truth, detections, KF estimate, interceptor, ENU axes, scale bar."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import ArrayLike, NDArray

from simulation.interceptor import InterceptorResult
from visualization import style

FloatArray = NDArray[np.float64]


def nice_scale_length(extent_m: float, fraction: float = 0.2) -> float:
    """Round length (1, 2 or 5 x 10^n metres) close to ``fraction * extent``."""
    target = max(extent_m * fraction, 1e-9)
    exp = np.floor(np.log10(target))
    for mult in (5.0, 2.0, 1.0):
        if mult * 10**exp <= target:
            return float(mult * 10**exp)
    return float(10**exp)


def _format_length(m: float) -> str:
    return f"{m / 1000:g} km" if m >= 1000 else f"{m:g} m"


def plot_scene_3d(
    radar_position: ArrayLike,
    truth_positions: FloatArray,
    detection_positions: FloatArray | None = None,
    estimate_positions: FloatArray | None = None,
    interceptor: InterceptorResult | None = None,
    scale_bar_m: float | None = None,
    title: str = "Drone trajectory, radar detections, KF estimate and interceptor (ENU)",
) -> Figure:
    """Draw the full 3D scene.

    Args:
        radar_position: Radar ENU position ``(3,)``.
        truth_positions: Ground-truth positions ``(N, 3)``.
        detection_positions: Detections converted to ENU ``(M, 3)``.
        estimate_positions: Filter position estimates ``(K, 3)``.
        interceptor: Engagement to draw (flight, launch site, intercept point).
        scale_bar_m: Scale bar length [m]; auto when ``None``.
        title: Figure title.

    Returns:
        The matplotlib figure (not shown).
    """
    import matplotlib.pyplot as plt

    style.apply_rcparams()
    radar = np.asarray(radar_position, dtype=float)
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_subplot(projection="3d")

    clouds = [radar[None, :], truth_positions]
    ax.plot(*truth_positions.T, **style.TRUTH)
    if detection_positions is not None and len(detection_positions):
        ax.scatter(*detection_positions.T, depthshade=False, **style.DETECTIONS)
        clouds.append(detection_positions)
    if estimate_positions is not None and len(estimate_positions):
        ax.plot(*estimate_positions.T, **style.ESTIMATE)
        clouds.append(estimate_positions)
    if interceptor is not None:
        flight = interceptor.trajectory.positions
        ax.plot(*flight.T, **style.INTERCEPTOR)
        clouds.append(flight)
        ax.scatter(*flight[0], depthshade=False, **style.INTERCEPTOR_LAUNCH)
        hit = interceptor.intercept_position
        if hit is not None:
            ax.scatter(*hit, depthshade=False, **style.INTERCEPT_POINT)
    ax.scatter(*radar, depthshade=False, **style.RADAR)

    # Start/end markers on the truth for direction of travel.
    ax.scatter(*truth_positions[0], color=style.TRUTH["color"], marker="o", s=40, depthshade=False)
    ax.text(*truth_positions[0], "  start", color=style.TEXT_SECONDARY, fontsize=8)

    pts = np.vstack(clouds)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = hi - lo
    extent = float(span.max())
    pad = 0.05 * extent
    lo = lo - pad
    hi = hi + pad
    lo[2] = min(lo[2], radar[2])

    # ENU axes from the radar.
    axis_len = 0.15 * extent
    for vec, name in zip(np.eye(3), ("E", "N", "U")):
        ax.quiver(*radar, *(vec * axis_len), color=style.TEXT_PRIMARY, linewidth=1.2, arrow_length_ratio=0.15)
        ax.text(*(radar + vec * axis_len * 1.12), name, color=style.TEXT_PRIMARY, fontsize=10, fontweight="bold")

    # Distance scale bar on the ground plane, along East.
    bar = scale_bar_m if scale_bar_m else nice_scale_length(extent)
    # Placed in the far East / near South ground corner, away from the radar glyph.
    start = np.array([hi[0] - pad - bar, lo[1] + pad, lo[2]])
    end = start + np.array([bar, 0.0, 0.0])
    ax.plot(*np.column_stack([start, end]), color=style.TEXT_PRIMARY, linewidth=3, solid_capstyle="butt")
    tick = 0.02 * extent
    for p in (start, end):
        ax.plot([p[0], p[0]], [p[1], p[1]], [p[2], p[2] + tick], color=style.TEXT_PRIMARY, linewidth=1.5)
    ax.text(*((start + end) / 2 + np.array([0, 0, 2 * tick])), f"scale: {_format_length(bar)}",
            color=style.TEXT_PRIMARY, fontsize=9, ha="center")

    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(np.maximum(hi - lo, 0.05 * extent))  # true metric proportions
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_zlabel("Up [m]")
    ax.set_title(title)
    ax.view_init(elev=25, azim=-60)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig
