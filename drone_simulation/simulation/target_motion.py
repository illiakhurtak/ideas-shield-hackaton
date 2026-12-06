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


def simulate_target(target: TargetConfig, time: TimeConfig) -> Trajectory:
    """Run the configured target motion from configuration objects.

    ``turn_rate_deg_s == 0`` dispatches to the exact constant-velocity
    model; otherwise the coordinated-turn model is used.
    """
    if target.turn_rate_deg_s == 0.0:
        return simulate_constant_velocity(target.initial_position_m, target.velocity_mps, time.duration_s, time.dt_s)
    return simulate_coordinated_turn(
        target.initial_position_m,
        target.velocity_mps,
        time.duration_s,
        time.dt_s,
        target.turn_rate_deg_s,
    )
