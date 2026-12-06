"""Pursuit visualisation: heading-offset arcs and target view-angle geometry.

For camera work the interesting quantity is the angle between the
interceptor nose (its velocity direction - where a body-fixed camera
looks) and the line of sight to the target. A straight collision course
keeps the target dead ahead (0 deg) for the whole flight; a heading
offset bends the flight, so the view angle starts near the offset and
decays as PN pulls onto the collision course, giving the camera changing
aspect angles along the way.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import ArrayLike, NDArray

from config import InterceptorConfig
from simulation.interceptor import InterceptorResult, simulate_intercept
from visualization import style

FloatArray = NDArray[np.float64]


def view_angle(
    interceptor: InterceptorResult,
    target_position: ArrayLike,
    target_velocity: ArrayLike,
) -> FloatArray:
    """Nose-camera angle to the target at every approach sample [deg].

    The angle between the interceptor velocity direction and the LOS to
    the target: 0 deg = target dead ahead. The LOS direction uses the
    exact constant-velocity target state at each sample time. The series
    stops when the target passes behind the nose plane (a camera would
    lose sight of it) and never runs past perigee.
    """
    p = interceptor.trajectory.positions
    v = interceptor.trajectory.velocities
    t = interceptor.trajectory.times[:, None]
    p_t = np.asarray(target_position, float)[None, :] + np.asarray(target_velocity, float)[None, :] * t
    los = p_t - p
    v_hat = v / np.linalg.norm(v, axis=1, keepdims=True)
    los_hat = los / np.maximum(np.linalg.norm(los, axis=1, keepdims=True), 1e-9)
    cos = np.clip(np.einsum("ij,ij->i", v_hat, los_hat), -1.0, 1.0)
    angles = np.degrees(np.arccos(cos))
    # Keep only the approach: stop at the first sample where the target has
    # passed behind the nose plane (cos < 0; the sampled point nearest
    # closest approach can already be past the target), and never past
    # perigee.
    behind = np.nonzero(cos < 0.0)[0]
    cut = min(int(np.argmin(interceptor.range_to_target)) + 1, int(behind[0]) if behind.size else angles.size)
    return angles[:cut]


def plot_pursuit_sweep(
    target_position: ArrayLike,
    target_velocity: ArrayLike,
    config: InterceptorConfig,
    offsets_deg: tuple[float, ...] = (10.0, 25.0, 45.0, 70.0),
) -> Figure:
    """Compare pursuit arcs for several heading offsets.

    Left: 3D scene with the target track, the launch site and one flight
    arc per offset. Right: nose-camera view angle to the target versus
    time, with the straight (zero offset) flight as reference - the room
    a camera has before PN flattens the approach.

    Args:
        target_position: Target ENU position at ``t0`` ``(3,)`` [m].
        target_velocity: Constant target ENU velocity ``(3,)`` [m/s].
        config: Base interceptor configuration; only ``heading_offset_deg``
            is varied.
        offsets_deg: Heading offsets to compare [deg].

    Returns:
        The matplotlib figure (not shown).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    style.apply_rcparams()
    target = np.asarray(target_position, float)
    velocity = np.asarray(target_velocity, float)

    reference = simulate_intercept(target, velocity, dataclasses.replace(config, heading_offset_deg=0.0))
    engagements = [
        (deg, simulate_intercept(target, velocity, dataclasses.replace(config, heading_offset_deg=deg)))
        for deg in offsets_deg
    ]

    fig = plt.figure(figsize=(13.5, 5.8))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2d = fig.add_subplot(1, 2, 2)
    cmap = plt.get_cmap("plasma")

    # 3D panel: target track, launch site, one arc per offset.
    t_end = max(res.trajectory.times[-1] for _, res in engagements)
    track = np.stack([target + velocity * s for s in np.linspace(0.0, t_end, 200)])
    ax3d.plot(*track.T, **style.TRUTH)
    ax3d.scatter(*reference.trajectory.positions[0], depthshade=False, **style.INTERCEPTOR_LAUNCH)
    arcs = []
    n = len(engagements)
    for i, (deg, res) in enumerate(engagements):
        color = cmap(0.15 + 0.75 * i / max(n - 1, 1))
        line, = ax3d.plot(*res.trajectory.positions.T, color=color, linewidth=2.0)
        arcs.append(Line2D([], [], color=color, linewidth=2.0, label=f"{deg:g} deg"))
    handles = [Line2D([], [], **{k: v for k, v in style.TRUTH.items() if k in ("color", "linestyle")}, label=style.TRUTH["label"])]
    handles += [Line2D([], [], color=style.INTERCEPTOR_LAUNCH["color"], marker=style.INTERCEPTOR_LAUNCH["marker"],
                       linestyle="", label=style.INTERCEPTOR_LAUNCH["label"])]
    handles += arcs
    ax3d.legend(handles=handles, loc="upper left")

    pts = np.vstack([track] + [res.trajectory.positions for _, res in engagements])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pad = 0.05 * float((hi - lo).max())
    lo, hi = lo - pad, hi + pad
    ax3d.set_xlim(lo[0], hi[0])
    ax3d.set_ylim(lo[1], hi[1])
    ax3d.set_zlim(lo[2], hi[2])
    ax3d.set_box_aspect(np.maximum(hi - lo, 0.05 * float((hi - lo).max())))
    ax3d.set_xlabel("East [m]")
    ax3d.set_ylabel("North [m]")
    ax3d.set_zlabel("Up [m]")
    ax3d.set_title("Pursuit arcs (heading-offset sweep)")
    ax3d.view_init(elev=25, azim=-60)

    # View-angle panel: angle between the nose and the target vs time.
    ang_ref = view_angle(reference, target, velocity)
    ax2d.plot(reference.trajectory.times[: len(ang_ref)], ang_ref,
              color=style.TEXT_SECONDARY, linewidth=1.6, linestyle=":", label="0 deg (straight)")
    for i, (deg, res) in enumerate(engagements):
        color = cmap(0.15 + 0.75 * i / max(n - 1, 1))
        ang = view_angle(res, target, velocity)
        ax2d.plot(res.trajectory.times[: len(ang)], ang, color=color, linewidth=2.0,
                  label=f"{deg:g} deg")
    ax2d.axhline(0.0, color=style.GRID, linewidth=0.8)
    ax2d.set(title="Nose-camera view angle to target", xlabel="Time [s]", ylabel="View angle [deg]")
    ax2d.text(0.99, 0.97, "0 deg = target dead ahead", transform=ax2d.transAxes,
              ha="right", va="top", color=style.TEXT_SECONDARY, fontsize=8)
    ax2d.legend(title="heading offset", loc="lower left")

    fig.tight_layout()
    return fig
