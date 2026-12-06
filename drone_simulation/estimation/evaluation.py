"""Estimation-error metrics against ground truth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from estimation.kalman_filter import TrackHistory
from models.state import Trajectory

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class EstimationErrors:
    """Per-scan estimation errors (estimate - truth).

    Attributes:
        times: Timestamps ``(N,)`` [s].
        state_error: ``(N, 6)`` error vectors.
        position_error_norm: ``(N,)`` Euclidean position error [m].
        velocity_error_norm: ``(N,)`` Euclidean velocity error [m/s].
        position_sigma: ``(N,)`` sqrt(trace(P_pos)) - filter's own 1-sigma
            3D position uncertainty [m].
        velocity_sigma: ``(N,)`` sqrt(trace(P_vel)) [m/s].
        nees: ``(N,)`` normalised estimation error squared (6-DOF).
    """

    times: FloatArray
    state_error: FloatArray
    position_error_norm: FloatArray
    velocity_error_norm: FloatArray
    position_sigma: FloatArray
    velocity_sigma: FloatArray
    nees: FloatArray

    def rmse(self, after_s: float = 0.0) -> tuple[float, float]:
        """(position RMSE [m], velocity RMSE [m/s]) for samples with t >= after_s."""
        m = self.times >= after_s
        return (
            float(np.sqrt(np.mean(self.position_error_norm[m] ** 2))),
            float(np.sqrt(np.mean(self.velocity_error_norm[m] ** 2))),
        )


def compute_estimation_errors(track: TrackHistory, truth: Trajectory) -> EstimationErrors:
    """Compare a filter track with the ground-truth trajectory at scan times."""
    true_states = truth.interpolate(track.times).reshape(-1, 6)
    err = track.states - true_states
    P = track.covariances
    nees = np.array([e @ np.linalg.solve(Pk, e) for e, Pk in zip(err, P)])
    return EstimationErrors(
        times=track.times,
        state_error=err,
        position_error_norm=np.linalg.norm(err[:, :3], axis=1),
        velocity_error_norm=np.linalg.norm(err[:, 3:], axis=1),
        position_sigma=np.sqrt(np.trace(P[:, :3, :3], axis1=1, axis2=2)),
        velocity_sigma=np.sqrt(np.trace(P[:, 3:, 3:], axis1=1, axis2=2)),
        nees=nees,
    )
