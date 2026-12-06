"""State and trajectory data models for the constant-velocity target.

State vector convention (ENU, SI)::

    x = [x, y, z, vx, vy, vz]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

STATE_DIM = 6


def cv_transition_matrix(dt: float) -> FloatArray:
    """Discrete-time constant-velocity transition matrix F(dt).

    ``x[k+1] = F x[k]`` with ``p += v dt`` and ``v`` unchanged.
    """
    F = np.eye(STATE_DIM)
    F[0:3, 3:6] = dt * np.eye(3)
    return F


@dataclass(frozen=True)
class TargetState:
    """Kinematic state of a point target at a single instant.

    Attributes:
        time: Timestamp [s].
        position: ENU position ``(3,)`` [m].
        velocity: ENU velocity ``(3,)`` [m/s].
    """

    time: float
    position: FloatArray
    velocity: FloatArray

    def as_vector(self) -> FloatArray:
        """Return the 6-element state vector ``[x, y, z, vx, vy, vz]``."""
        return np.concatenate([self.position, self.velocity])

    @classmethod
    def from_vector(cls, time: float, vector: ArrayLike) -> TargetState:
        """Build a state from a 6-element vector."""
        v = np.asarray(vector, dtype=float).reshape(STATE_DIM)
        return cls(float(time), v[:3].copy(), v[3:].copy())


@dataclass(frozen=True)
class Trajectory:
    """Time-ordered sequence of target states.

    Attributes:
        times: Timestamps ``(N,)`` [s], strictly increasing.
        states: State vectors ``(N, 6)``.
    """

    times: FloatArray
    states: FloatArray

    def __post_init__(self) -> None:
        if self.states.ndim != 2 or self.states.shape[1] != STATE_DIM:
            raise ValueError("states must have shape (N, 6)")
        if self.times.shape[0] != self.states.shape[0]:
            raise ValueError("times and states length mismatch")

    def __len__(self) -> int:
        return int(self.times.shape[0])

    @property
    def positions(self) -> FloatArray:
        """Positions ``(N, 3)``."""
        return self.states[:, 0:3]

    @property
    def velocities(self) -> FloatArray:
        """Velocities ``(N, 3)``."""
        return self.states[:, 3:6]

    def state_at_index(self, k: int) -> TargetState:
        """Return the k-th sample as a :class:`TargetState`."""
        return TargetState.from_vector(self.times[k], self.states[k])

    def interpolate(self, t: ArrayLike) -> FloatArray:
        """Linearly interpolate states at time(s) ``t``.

        Exact for constant-velocity motion. Times outside the trajectory
        span are clamped to the end points.

        Returns:
            ``(6,)`` for scalar ``t`` or ``(M, 6)`` for an array.
        """
        t_arr = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.column_stack([np.interp(t_arr, self.times, self.states[:, i]) for i in range(STATE_DIM)])
        return out[0] if np.ndim(t) == 0 else out
