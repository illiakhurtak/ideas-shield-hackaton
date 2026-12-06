"""Proportional-navigation interceptor against the constant-velocity target.

Guidance law (pure proportional navigation, PPN)
------------------------------------------------
Let ``r`` be the line-of-sight (LOS) vector from interceptor to target and
``v_rel = v_target - v_interceptor`` its rate of change. The LOS angular-rate
vector and the commanded acceleration are::

    omega = (r x v_rel) / (r . r)            [rad/s]
    a_cmd = N * (omega x v_interceptor)      [m/s^2]

``a_cmd`` is perpendicular to the interceptor velocity by construction
(cross product), so the flight speed is constant and the command only
rotates the velocity vector. ``|a_cmd|`` saturates at
``max_lateral_accel_mps2``.

Velocity is advanced with the speed-preserving rotation
``v[k+1] = V * normalise(v[k] + a dt)`` and position with the trapezoidal
rule; at the default ``guidance_dt_s`` the discretisation error is orders
of magnitude below the reported miss distances.

The engagement ends at the closest approach - when the interceptor-target
range stops decreasing (perigee passage) or at ``max_flight_time_s``.
A closest approach within ``capture_radius_m`` counts as a hit.

Initial heading
---------------
``"lead"`` aims the interceptor at the analytic lead point of the
constant-velocity target (the collision-course solution of
:func:`lead_intercept_time`). On that geometry the LOS does not rotate,
PN commands zero acceleration and the flight is a straight line into the
intercept point. ``"target"`` boresights the target at launch and PN must
pull the lead itself, which shows the classic PN curvature.
``heading_offset_deg`` rotates the initial heading away from the aim
direction within ``heading_offset_axis`` (lateral or vertical) plane, so
PN has to bend the flight back onto a collision course. The result is a
smooth, parabola-like pursuit arc whose bow grows with the offset angle;
PN still terminates on a collision course, so the engagement ends in a
hit for any reasonable offset.

Assumptions and limitations
---------------------------
* **Target knowledge modes.** ``target_track=None`` with the pipeline
  default (``guidance_source="truth"``) feeds guidance the exact ground
  truth - reported miss distances are best-case. ``guidance_source="track"``
  feeds the Kalman track instead: causal, scan-rate states predicted
  forward between updates, so radar noise, filter lag and coverage loss
  all reach the miss distance (realistic mode).
* Constant speed, point mass, no gravity, drag or thrust transients.
  With ``target_trajectory`` a manoeuvring true state is used directly.
* Single target, no sensor latency beyond the scan rate, no clutter or
  decoys.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from config import InterceptorConfig
from estimation.kalman_filter import TrackHistory
from models.state import Trajectory

FloatArray = NDArray[np.float64]

_LOS_EPSILON_M = 1e-9  # range below which the target is considered reached


def lead_intercept_time(
    target_position: ArrayLike,
    target_velocity: ArrayLike,
    interceptor_position: ArrayLike,
    speed: float,
) -> float | None:
    """Earliest intercept time for a straight, constant-``speed`` flight.

    Solves ``|p_t0 - p_i + v t| = V t`` for the smallest positive root,
    i.e. where the constant-velocity target crosses the sphere growing
    around the interceptor.

    Returns:
        Intercept time [s], ``0.0`` if the interceptor already coincides
        with the target, or ``None`` when the interceptor is not faster
        than the target (no straight-line solution exists).
    """
    if speed <= 0:
        raise ValueError("speed must be positive")
    d = np.asarray(target_position, dtype=float) - np.asarray(interceptor_position, dtype=float)
    v = np.asarray(target_velocity, dtype=float)
    c = float(d @ d)
    if c == 0.0:
        return 0.0
    a = float(v @ v) - speed**2
    if a >= 0.0:
        return None
    b = 2.0 * float(d @ v)
    disc = max(b * b - 4.0 * a * c, 0.0)
    root = np.sqrt(disc)
    positive = [t for t in ((-b - root) / (2 * a), (-b + root) / (2 * a)) if t > 0.0]
    return min(positive) if positive else None


@dataclass(frozen=True)
class InterceptorResult:
    """Simulated engagement.

    Attributes:
        config: Interceptor configuration used.
        trajectory: Flight samples; times are absolute simulation time.
        range_to_target: Interceptor-target range at each sample [m].
        lateral_accel: Commanded lateral acceleration magnitude at each
            sample [m/s^2] (after saturation). ``0`` at the terminal
            sample, where the flight has ended.
        command: Commanded acceleration vector at each sample
            ``(N, 3)`` [m/s^2], after saturation; zero rows where the
            flight is over.
        intercept: True when the closest approach is within the capture
            radius.
        intercept_time: Absolute time of closest approach [s] when the
            engagement is a hit, else ``None``.
        miss_distance_m: Closest approach achieved [m].
        peak_lateral_accel_mps2: Largest commanded acceleration [m/s^2].
    """

    config: InterceptorConfig
    trajectory: Trajectory
    range_to_target: FloatArray
    lateral_accel: FloatArray
    command: FloatArray
    intercept: bool
    intercept_time: float | None
    miss_distance_m: float
    peak_lateral_accel_mps2: float

    @property
    def intercept_position(self) -> FloatArray | None:
        """Interceptor ENU position at closest approach when it hit."""
        if self.intercept_time is None:
            return None
        return self.trajectory.interpolate(self.intercept_time)[:3]


def _offset_heading(heading: FloatArray, config: InterceptorConfig) -> FloatArray:
    """Rotate the aim heading by ``heading_offset_deg`` within its offset plane.

    ``"lateral"`` bends the heading sideways (perpendicular to the LOS in
    the horizontal plane); ``"vertical"`` bends it up or down within the
    vertical plane containing the LOS. Degenerate geometries (LOS parallel
    to the chosen plane normal) fall back to the East direction.
    """
    angle = np.radians(config.heading_offset_deg)
    if angle == 0.0:
        return heading
    up = np.array([0.0, 0.0, 1.0])
    if config.heading_offset_axis == "vertical":
        perp = up - (up @ heading) * heading  # component of up across the LOS
    else:  # lateral: horizontal perpendicular to the LOS
        perp = np.cross(up, heading)
    norm = float(np.linalg.norm(perp))
    perp = np.array([1.0, 0.0, 0.0]) / np.sqrt(2.0) if norm < 1e-9 else perp / norm
    return heading * np.cos(angle) + perp * np.sin(angle)


def _track_state_at(
    track: TrackHistory,
    t: float,
    cue_position: FloatArray,
    cue_velocity: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Causal target state from a KF track: no future information.

    Uses the last scan at or before ``t`` and predicts forward with its
    estimated velocity (constant between scans - the CV assumption of the
    track itself). Before the first scan (target not yet detected) the
    launch cue is propagated instead.
    """
    if t <= float(track.times[0]):
        return cue_position + cue_velocity * t, cue_velocity
    i = min(int(np.searchsorted(track.times, t, side="right")) - 1, len(track.times) - 1)
    state = track.states[i]
    return state[:3] + state[3:] * (t - float(track.times[i])), state[3:].copy()


def _initial_heading(
    target_position: FloatArray,
    target_velocity: FloatArray,
    launch: FloatArray,
    config: InterceptorConfig,
) -> FloatArray:
    """Unit launch direction towards the aim point, then offset by the configured angle."""
    if config.initial_heading == "lead":
        t_hit = lead_intercept_time(target_position, target_velocity, launch, config.speed_mps)
        if t_hit is None:
            raise ValueError("initial_heading='lead' requires speed_mps greater than the target speed")
        aim = target_position + target_velocity * t_hit
    else:
        aim = target_position
    d = aim - launch
    norm = float(np.linalg.norm(d))
    if norm < _LOS_EPSILON_M:
        raise ValueError("the launch site coincides with the aim point; use a distinct position")
    return _offset_heading(d / norm, config)


def simulate_intercept(
    target_initial_position: ArrayLike,
    target_velocity: ArrayLike,
    config: InterceptorConfig,
    target_trajectory: Trajectory | None = None,
    target_track: TrackHistory | None = None,
) -> InterceptorResult:
    """Fly a pure-PN engagement against the target.

    Args:
        target_initial_position: Target ENU position at ``t0`` ``(3,)`` [m].
        target_velocity: Target ENU velocity ``(3,)`` [m/s] at ``t0``; used
            for the initial lead solution and as the launch cue when the
            track has not started yet.
        config: Interceptor parameters.
        target_trajectory: True target motion: guidance reads the target
            state from it at every step, so a manoeuvring target is fought
            with its actual position and velocity. Best case.
        target_track: KF track (radar + filter output). Guidance uses only
            **causal** information: the last scan at or before the current
            time, predicted forward with its estimated velocity. Radar
            noise and filter lag therefore reach the miss distance.
            Takes precedence over ``target_trajectory``.

    Returns:
        The full flight history and the engagement outcome.
    """
    if config.speed_mps <= 0:
        raise ValueError("speed_mps must be positive")
    if config.nav_constant <= 0:
        raise ValueError("nav_constant must be positive")
    if config.max_lateral_accel_mps2 <= 0:
        raise ValueError("max_lateral_accel_mps2 must be positive")
    if config.guidance_dt_s <= 0:
        raise ValueError("guidance_dt_s must be positive")
    if config.max_flight_time_s <= 0:
        raise ValueError("max_flight_time_s must be positive")
    if config.capture_radius_m < 0:
        raise ValueError("capture_radius_m must be non-negative")
    if config.launch_delay_s < 0:
        raise ValueError("launch_delay_s must be non-negative")
    if config.initial_heading not in ("lead", "target"):
        raise ValueError(f"unknown initial_heading {config.initial_heading!r}")
    if not np.isfinite(config.heading_offset_deg):
        raise ValueError("heading_offset_deg must be finite")
    if config.heading_offset_axis not in ("lateral", "vertical"):
        raise ValueError(f"unknown heading_offset_axis {config.heading_offset_axis!r}")

    if target_track is not None:
        cue_position = np.asarray(target_initial_position, float)
        cue_velocity = np.asarray(target_velocity, float)
        p_t0, v_target = _track_state_at(target_track, float(config.launch_delay_s), cue_position, cue_velocity)
    elif target_trajectory is not None:
        tgt0 = target_trajectory.interpolate(float(config.launch_delay_s))
        p_t0, v_target = tgt0[:3].copy(), tgt0[3:].copy()
    else:
        p_t0 = np.asarray(target_initial_position, float) + np.asarray(target_velocity, float) * config.launch_delay_s
        v_target = np.asarray(target_velocity, float)
    launch = np.asarray(config.launch_position_m, float)

    n_steps = int(np.floor(config.max_flight_time_s / config.guidance_dt_s + 1e-9))
    times = config.launch_delay_s + config.guidance_dt_s * np.arange(n_steps + 1)
    states = np.empty((n_steps + 1, 6))
    states[0] = np.concatenate([launch, config.speed_mps * _initial_heading(p_t0, v_target, launch, config)])
    ranges = np.empty(n_steps + 1)
    lateral = np.zeros(n_steps + 1)
    commands = np.zeros((n_steps + 1, 3))

    # Perigee detection: the range must exceed the running minimum by more
    # than this hysteresis before the flight is declared past closest approach.
    r0 = float(np.linalg.norm(p_t0 - launch))
    hysteresis = max(1e-6, 1e-9 * r0)
    # The running minimum starts from the first *evaluated* range (truth in
    # track mode), which can differ from the sensed r0 by metres.
    r_min, t_min = np.inf, float(times[0])
    n_kept = n_steps + 1
    cue_p = np.asarray(target_initial_position, float)
    cue_v = np.asarray(target_velocity, float)
    # Ranges are smooth unless the evaluation reference falls back to the
    # noisy guidance source (track given but no truth to score against).
    smooth_ranges = not (target_track is not None and target_trajectory is None)
    p_target = p_t0.copy()
    for k in range(n_steps + 1):
        # What the interceptor senses: the exact truth, or the causal KF track.
        if target_track is not None:
            g_p, g_v = _track_state_at(target_track, float(times[k]), cue_p, cue_v)
        elif target_trajectory is not None:
            gs = target_trajectory.interpolate(float(times[k]))
            g_p, g_v = gs[:3], gs[3:]
        else:
            g_p, g_v = p_target, v_target
        # What the engagement is scored against: the truth when available.
        if target_track is not None and target_trajectory is not None:
            es = target_trajectory.interpolate(float(times[k]))
            e_p, e_v = es[:3], es[3:]
        else:
            e_p, e_v = g_p, g_v

        r_vec = e_p - states[k, :3]
        rng = float(np.linalg.norm(r_vec))
        ranges[k] = rng
        if rng < r_min:
            r_min, t_min = rng, float(times[k])
        elif smooth_ranges and rng > r_min + hysteresis:
            # In-flight perigee detection needs smooth ranges; scoring a
            # track-guided flight against its own noisy source would
            # false-trigger immediately.
            n_kept = k + 1
            break
        if rng < _LOS_EPSILON_M:
            n_kept = k + 1
            break
        if k == n_steps:
            break  # no integration step follows the last sample

        r_sensed = g_p - states[k, :3]
        rng_sensed = max(float(np.linalg.norm(r_sensed)), _LOS_EPSILON_M)
        omega = np.cross(r_sensed, g_v - states[k, 3:]) / (rng_sensed * rng_sensed)
        a_cmd = config.nav_constant * np.cross(omega, states[k, 3:])
        norm_a = float(np.linalg.norm(a_cmd))
        lateral[k] = min(norm_a, config.max_lateral_accel_mps2)
        if norm_a > config.max_lateral_accel_mps2:
            a_cmd *= config.max_lateral_accel_mps2 / norm_a
        commands[k] = a_cmd
        v_next = states[k, 3:] + a_cmd * config.guidance_dt_s
        v_next = config.speed_mps * v_next / np.linalg.norm(v_next)
        states[k + 1, :3] = states[k, :3] + 0.5 * (states[k, 3:] + v_next) * config.guidance_dt_s
        states[k + 1, 3:] = v_next
        if target_trajectory is None and target_track is None:
            p_target = p_target + v_target * config.guidance_dt_s

    return InterceptorResult(
        config=config,
        trajectory=Trajectory(times[:n_kept], states[:n_kept]),
        range_to_target=ranges[:n_kept],
        lateral_accel=lateral[:n_kept],
        command=commands[:n_kept],
        intercept=bool(r_min <= config.capture_radius_m),
        intercept_time=t_min if r_min <= config.capture_radius_m else None,
        miss_distance_m=float(r_min),
        peak_lateral_accel_mps2=float(np.max(lateral[:n_kept])),
    )
