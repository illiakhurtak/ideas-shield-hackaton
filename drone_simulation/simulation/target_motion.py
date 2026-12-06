"""Discrete-time constant-velocity target motion."""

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


def simulate_target(target: TargetConfig, time: TimeConfig) -> Trajectory:
    """Run :func:`simulate_constant_velocity` from configuration objects."""
    return simulate_constant_velocity(target.initial_position_m, target.velocity_mps, time.duration_s, time.dt_s)
