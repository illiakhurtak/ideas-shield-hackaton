"""Interactive live view of the 10 km slalom-chase scenario.

Opens two windows: the 3D scene (drag inside it to rotate, toolbar to
zoom/pan) and a top-down map. Close the windows to exit.

Usage:
    python drone_simulation/view_slalom_live.py
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config import DEFAULT_CONFIG, SimulationConfig  # noqa: E402
from geometry.coordinates import radar_to_cartesian  # noqa: E402
from main import run  # noqa: E402
from visualization import style  # noqa: E402
from visualization.plot_3d import plot_scene_3d  # noqa: E402

K = 240.0 / 1105.0  # scale factor: 46 km slalom shrunk to a 10 km path


def slalom_config() -> SimulationConfig:
    """The 10 km, 8-leg slalom transit chased from an astern ground site."""
    segments = tuple(
        (round(d * K, 2), round(r / K, 2))
        for d, r in ((120, 0.0), (30, 2.0), (90, 0.0), (40, -2.5), (90, 0.0),
                     (25, 3.0), (80, 0.0), (30, -2.0), (600, 0.0))
    )
    return dataclasses.replace(
        DEFAULT_CONFIG,
        time=dataclasses.replace(DEFAULT_CONFIG.time, duration_s=240.0),
        target=dataclasses.replace(
            DEFAULT_CONFIG.target,
            initial_position_m=(6000.0, 3000.0, 500.0),
            velocity_mps=(-36.0, -21.0, 1.2),
            turn_segments=segments,
        ),
        interceptor=dataclasses.replace(
            DEFAULT_CONFIG.interceptor,
            launch_position_m=(6655.8, 3382.4, 0.0),
            heading_offset_deg=25.0,
            launch_delay_s=52.0,
        ),
    )


def main() -> int:
    result = run(slalom_config())
    ic = result.interceptor

    fig3d = plot_scene_3d(
        result.config.radar.position_m,
        result.truth.positions,
        result.detection_positions,
        result.track.positions[result.track.updated],
        interceptor=ic,
        title=(f"10 km slalom chase (interactive: drag to rotate) | "
               f"chase {ic.config.launch_delay_s:.0f}-{ic.intercept_time:.0f} s, "
               f"miss {ic.miss_distance_m:.2f} m"),
    )

    import matplotlib.pyplot as plt

    style.apply_rcparams()
    fig2, ax = plt.subplots(figsize=(13, 9))
    ax.plot(result.truth.positions[:, 0], result.truth.positions[:, 1], **style.TRUTH)
    det = result.radar_arrays["detected"]
    m = result.radar_arrays["measured"][det]
    det_pos = radar_to_cartesian(m[:, 0], m[:, 1], m[:, 2], result.config.radar.position_m).reshape(-1, 3)
    ax.scatter(det_pos[:, 0], det_pos[:, 1], **style.DETECTIONS)
    up = result.track.updated
    ax.plot(result.track.positions[up, 0], result.track.positions[up, 1], **style.ESTIMATE)
    flight = ic.trajectory.positions
    ax.plot(flight[:, 0], flight[:, 1], **style.INTERCEPTOR)
    ax.scatter(*ic.intercept_position[:2], **style.INTERCEPT_POINT)
    ax.scatter(flight[0, 0], flight[0, 1], **style.INTERCEPTOR_LAUNCH)
    ax.scatter(*result.truth.positions[0, :2], color=style.TRUTH["color"], s=50, zorder=5)
    ax.annotate("A", result.truth.positions[0, :2], xytext=(6, 6), textcoords="offset points",
                color=style.TEXT_PRIMARY, fontsize=11, fontweight="bold")
    ax.annotate("B", result.truth.positions[-1, :2], xytext=(6, 6), textcoords="offset points",
                color=style.TEXT_PRIMARY, fontsize=11, fontweight="bold")
    ax.annotate("launch", flight[0, :2], xytext=(6, -14), textcoords="offset points",
                color=style.TEXT_PRIMARY, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_title("Top-down: slalom transit and chase")
    ax.legend(loc="lower left")

    print("Interactive windows open: drag inside the 3D view to rotate; close the windows to exit.")
    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
