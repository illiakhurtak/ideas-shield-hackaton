"""2D time-series plots: position, velocity, range, radial velocity, errors, engagement."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from estimation.evaluation import EstimationErrors
from estimation.kalman_filter import TrackHistory
from models.state import Trajectory
from simulation.interceptor import InterceptorResult
from visualization import style


def plot_metrics(
    truth: Trajectory,
    track: TrackHistory,
    radar_arrays: dict[str, np.ndarray],
    errors: EstimationErrors,
    interceptor: InterceptorResult | None = None,
) -> Figure:
    """Time-series summary figure.

    Panels: position vs time, velocity vs time, range vs time, radial
    velocity vs time, position error vs time, velocity error vs time,
    and, when an ``interceptor`` is given, interceptor-target range and
    commanded lateral acceleration vs time.
    Truth is solid, KF estimate dashed, detections are ``x`` markers.

    Args:
        truth: Ground-truth trajectory.
        track: Filter output.
        radar_arrays: Output of
            :func:`models.radar_measurement.observations_to_arrays`.
        errors: Output of :func:`estimation.evaluation.compute_estimation_errors`.
        interceptor: Engagement to plot (optional).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    style.apply_rcparams()
    n_rows = 4 if interceptor is not None else 3
    fig, axes = plt.subplots(n_rows, 2, figsize=(13, 11 + 3.5 * (n_rows - 3)), sharex=True)
    if interceptor is not None:
        (ax_pos, ax_vel), (ax_rng, ax_rdot), (ax_perr, ax_verr), (ax_irng, ax_ia) = axes
    else:
        (ax_pos, ax_vel), (ax_rng, ax_rdot), (ax_perr, ax_verr) = axes

    # Position / velocity components: colour = axis, style = truth vs estimate.
    for i, (c, name) in enumerate(zip(style.AXIS_COLORS, style.AXIS_NAMES)):
        ax_pos.plot(truth.times, truth.positions[:, i], color=c, linewidth=2.0)
        ax_pos.plot(track.times, track.positions[:, i], color=c, linewidth=1.5, linestyle="--")
        ax_vel.plot(truth.times, truth.velocities[:, i], color=c, linewidth=2.0)
        ax_vel.plot(track.times, track.velocities[:, i], color=c, linewidth=1.5, linestyle="--")
        ax_pos.annotate(name, (truth.times[-1], truth.positions[-1, i]), xytext=(4, 0),
                        textcoords="offset points", color=style.TEXT_PRIMARY, fontsize=8, va="center")
    comp_handles = [Line2D([], [], color=c, linewidth=2, label=n) for c, n in zip(style.AXIS_COLORS, style.AXIS_NAMES)]
    comp_handles += [
        Line2D([], [], color=style.TEXT_SECONDARY, linewidth=2, label="truth"),
        Line2D([], [], color=style.TEXT_SECONDARY, linewidth=1.5, linestyle="--", label="estimate"),
    ]
    ax_pos.set(title="Position vs time", ylabel="Position [m]")
    ax_pos.legend(handles=comp_handles, ncol=2)
    ax_vel.set(title="Velocity vs time", ylabel="Velocity [m/s]")
    ax_vel.legend(handles=comp_handles, ncol=2)
    v_true = truth.velocities
    v_pad = max(5.0, 0.5 * float(np.ptp(v_true)))
    ax_vel.set_ylim(v_true.min() - v_pad, v_true.max() + v_pad)  # keep the init transient from dominating

    t, det = radar_arrays["time"], radar_arrays["detected"]
    meas, tru = radar_arrays["measured"], radar_arrays["truth"]
    for ax, col, title, unit in ((ax_rng, 0, "Radar range vs time", "Range [m]"),
                                 (ax_rdot, 3, "Radial velocity vs time", "Radial velocity [m/s]")):
        ax.plot(t, tru[:, col], **style.TRUTH)
        ax.scatter(t[det], meas[det, col], **style.DETECTIONS)
        ax.set(title=title, ylabel=unit)
        ax.legend()
    ax_rng.text(0.01, 0.02, f"missed scans: {int((~det).sum())}/{len(det)}", transform=ax_rng.transAxes,
                ha="left", va="bottom", color=style.TEXT_SECONDARY, fontsize=8)

    for ax, err, sig, title, unit in (
        (ax_perr, errors.position_error_norm, errors.position_sigma, "Position error vs time", "|error| [m]"),
        (ax_verr, errors.velocity_error_norm, errors.velocity_sigma, "Velocity error vs time", "|error| [m/s]"),
    ):
        ax.plot(errors.times, err, color=style.ESTIMATE["color"], linewidth=2.0, label="KF error")
        ax.plot(errors.times, sig, color=style.TEXT_SECONDARY, linewidth=1.2, linestyle=":",
                label="filter 1σ (√trace P)")
        ax.set_yscale("log")
        ax.set(title=title, ylabel=unit, xlabel=None if interceptor is not None else "Time [s]")
        ax.legend()

    if interceptor is not None:
        ax_irng.plot(interceptor.trajectory.times, interceptor.range_to_target, **style.INTERCEPTOR)
        ax_irng.set(title="Interceptor-target range vs time", ylabel="Range [m]")
        if interceptor.intercept:
            ax_irng.axvline(interceptor.intercept_time, color=style.INTERCEPTOR["color"],
                            linewidth=1.0, linestyle=":")
            ax_irng.text(interceptor.intercept_time, 0.97, f"  intercept, miss {interceptor.miss_distance_m:.2f} m",
                         transform=ax_irng.get_xaxis_transform(), color=style.TEXT_PRIMARY, fontsize=8, va="top")
        ax_ia.plot(interceptor.trajectory.times, interceptor.lateral_accel, **style.INTERCEPTOR)
        ax_ia.axhline(interceptor.config.max_lateral_accel_mps2, color=style.TEXT_SECONDARY,
                      linewidth=1.2, linestyle=":", label="command limit")
        ax_ia.set(title="Lateral acceleration vs time", ylabel="|a_cmd| [m/s^2]", xlabel="Time [s]")
        ax_ia.legend()

    pos_rmse, vel_rmse = errors.rmse(after_s=float(errors.times[0]) + 10.0)
    ax_perr.text(0.99, 0.97, f"RMSE (t > 10 s): {pos_rmse:.1f} m", transform=ax_perr.transAxes,
                 ha="right", va="top", color=style.TEXT_PRIMARY, fontsize=9)
    ax_verr.text(0.99, 0.97, f"RMSE (t > 10 s): {vel_rmse:.2f} m/s", transform=ax_verr.transAxes,
                 ha="right", va="top", color=style.TEXT_PRIMARY, fontsize=9)

    fig.tight_layout()
    return fig
