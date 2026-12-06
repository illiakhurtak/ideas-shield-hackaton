"""Discrete-time target motion: constant velocity and coordinated turn."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from config import TargetConfig, TimeConfig
from models.state import Trajectory, cv_transition_matrix


def simulate_constant_velocity(
    initial_position: ArrayLike,
    velocity: ArrayLike,
    duration_s: float,
    dt_s: float,
    start_time_s: float = 0.0,
) -> Trajectory:
    """Propagate a straight-line, constant-velocity target.

    Uses the discrete model ``x[k+1] = F(dt) x[k]`` without process noise, so
    the result is the exact ground truth ``p(t) = p0 + v t``.

    Args:
        initial_position: ENU position at ``start_time_s`` ``(3,)`` [m].
        velocity: Constant ENU velocity ``(3,)`` [m/s].
        duration_s: Simulated span [s] (> 0).
        dt_s: Timestep [s] (> 0). ``duration_s / dt_s`` should be an integer;
            otherwise the last step is the largest one not exceeding duration.
        start_time_s: Time of the first sample [s].

    Returns:
        Trajectory with ``floor(duration/dt) + 1`` samples, including t0.
    """
    if dt_s <= 0 or duration_s <= 0:
        raise ValueError("duration_s and dt_s must be positive")
    n_steps = int(np.floor(duration_s / dt_s + 1e-9))
    times = start_time_s + dt_s * np.arange(n_steps + 1)

    F = cv_transition_matrix(dt_s)
    states = np.empty((n_steps + 1, 6))
    states[0] = np.concatenate([np.asarray(initial_position, float), np.asarray(velocity, float)])
    for k in range(n_steps):
        states[k + 1] = F @ states[k]
    return Trajectory(times=times, states=states)


def simulate_coordinated_turn(
    initial_position: ArrayLike,
    velocity: ArrayLike,
    duration_s: float,
    dt_s: float,
    turn_rate_deg_s: float,
    start_time_s: float = 0.0,
) -> Trajectory:
    """Propagate a target flying a constant-rate horizontal turn.

    Each step the velocity vector is rotated by ``turn_rate * dt`` about
    the Up axis (right-hand rule: positive rate turns East towards North,
    i.e. left as seen from above) and the position advances with the
    *pre-turn* velocity. Speed, vertical rate and altitude are preserved,
    so the horizontal projection is a circle of radius
    ``|v_horizontal| / turn_rate`` [m].

    Args:
        initial_position: ENU position at ``start_time_s`` ``(3,)`` [m].
        velocity: Initial ENU velocity ``(3,)`` [m/s].
        duration_s: Simulated span [s] (> 0).
        dt_s: Timestep [s] (> 0).
        turn_rate_deg_s: Constant turn rate [deg/s]; must be finite.
        start_time_s: Time of the first sample [s].

    Returns:
        Trajectory with ``floor(duration/dt) + 1`` samples, including t0.
    """
    if dt_s <= 0 or duration_s <= 0:
        raise ValueError("duration_s and dt_s must be positive")
    if not np.isfinite(turn_rate_deg_s):
        raise ValueError("turn_rate_deg_s must be finite")
    turn_rate_deg_s = float(turn_rate_deg_s)
    n_steps = int(np.floor(duration_s / dt_s + 1e-9))
    times = start_time_s + dt_s * np.arange(n_steps + 1)

    omega = np.radians(turn_rate_deg_s) * dt_s
    c, s = np.cos(omega), np.sin(omega)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    states = np.empty((n_steps + 1, 6))
    states[0] = np.concatenate([np.asarray(initial_position, float), np.asarray(velocity, float)])
    for k in range(n_steps):
        states[k + 1, :3] = states[k, :3] + states[k, 3:] * dt_s
        states[k + 1, 3:] = rotation @ states[k, 3:]
    return Trajectory(times=times, states=states)


def simulate_turn_schedule(
    initial_position: ArrayLike,
    velocity: ArrayLike,
    duration_s: float,
    dt_s: float,
    segments: tuple[tuple[float, float], ...],
    start_time_s: float = 0.0,
) -> Trajectory:
    """Propagate a target following a manoeuvre schedule from A to B.

    The schedule is a sequence of ``(duration_s, turn_rate_deg_s)``
    segments executed in order; within each segment the motion is a
    coordinated turn (or straight for rate 0), and after the last segment
    the target flies straight for the remainder of the span. Speed and
    vertical rate are preserved throughout, so the path always makes
    forward progress — a chain of straight stretches and arcs, without
    closed loops unless a segment deliberately turns a full circle.

    Args:
        initial_position: ENU position at ``start_time_s`` ``(3,)`` [m].
        velocity: Initial ENU velocity ``(3,)`` [m/s].
        duration_s: Simulated span [s] (> 0).
        dt_s: Timestep [s] (> 0).
        segments: ``(duration_s, turn_rate_deg_s)`` pairs in order; each
            duration must be positive and each rate finite.
        start_time_s: Time of the first sample [s].

    Returns:
        Trajectory with ``floor(duration/dt) + 1`` samples, including t0.
    """
    if dt_s <= 0 or duration_s <= 0:
        raise ValueError("duration_s and dt_s must be positive")
    for seg_duration, seg_rate in segments:
        if seg_duration <= 0:
            raise ValueError("segment durations must be positive")
        if not np.isfinite(seg_rate):
            raise ValueError("segment turn rates must be finite")
    n_steps = int(np.floor(duration_s / dt_s + 1e-9))
    times = start_time_s + dt_s * np.arange(n_steps + 1)

    # Per-step turn rate [deg/s] from the segment schedule.
    rates_deg = np.zeros(n_steps)
    elapsed = 0.0
    for seg_duration, seg_rate in segments:
        k0 = int(round(elapsed / dt_s))
        k1 = int(round((elapsed + seg_duration) / dt_s))
        rates_deg[k0:min(k1, n_steps)] = seg_rate
        elapsed += seg_duration
        if elapsed >= duration_s:
            break

    states = np.empty((n_steps + 1, 6))
    states[0] = np.concatenate([np.asarray(initial_position, float), np.asarray(velocity, float)])
    for k in range(n_steps):
        omega = np.radians(rates_deg[k]) * dt_s
        c, s = np.cos(omega), np.sin(omega)
        vx, vy = states[k, 3], states[k, 4]
        states[k + 1, :3] = states[k, :3] + states[k, 3:] * dt_s
        states[k + 1, 3] = c * vx - s * vy
        states[k + 1, 4] = s * vx + c * vy
        states[k + 1, 5] = states[k, 5]
    return Trajectory(times=times, states=states)


def simulate_target(target: TargetConfig, time: TimeConfig) -> Trajectory:
    """Run the configured target motion from configuration objects.

    Non-empty ``turn_segments`` take precedence; otherwise
    ``turn_rate_deg_s == 0`` dispatches to the exact constant-velocity
    model and a non-zero rate to the coordinated-turn model.
    """
    if target.turn_segments:
        return simulate_turn_schedule(
            target.initial_position_m,
            target.velocity_mps,
            time.duration_s,
            time.dt_s,
            target.turn_segments,
        )
    if target.turn_rate_deg_s != 0.0:
        return simulate_coordinated_turn(
            target.initial_position_m,
            target.velocity_mps,
            time.duration_s,
            time.dt_s,
            target.turn_rate_deg_s,
        )
    return simulate_constant_velocity(target.initial_position_m, target.velocity_mps, time.duration_s, time.dt_s)
