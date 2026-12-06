"""Constant-velocity target motion."""

import numpy as np
import pytest

from config import TargetConfig, TimeConfig
from models.state import TargetState, cv_transition_matrix
from simulation.target_motion import simulate_constant_velocity, simulate_target


def test_constant_velocity_matches_analytic():
    p0, v = np.array([3000.0, 3900.0, 600.0]), np.array([-25.0, -15.0, 1.5])
    traj = simulate_constant_velocity(p0, v, duration_s=60.0, dt_s=0.1)
    assert len(traj) == 601
    assert traj.times[-1] == pytest.approx(60.0)
    np.testing.assert_allclose(traj.positions, p0 + np.outer(traj.times, v), atol=1e-8)
    np.testing.assert_allclose(traj.velocities, np.tile(v, (601, 1)))


def test_transition_matrix():
    F = cv_transition_matrix(2.0)
    x = np.array([1, 2, 3, 10, 20, 30.0])
    np.testing.assert_allclose(F @ x, [21, 42, 63, 10, 20, 30])


def test_interpolation_is_exact_for_cv():
    traj = simulate_constant_velocity([0, 0, 0], [1, 2, 3], 10.0, 1.0)
    np.testing.assert_allclose(traj.interpolate(2.25), [2.25, 4.5, 6.75, 1, 2, 3])
    assert traj.interpolate(np.array([0.5, 1.5])).shape == (2, 6)


def test_state_model_round_trip():
    s = TargetState.from_vector(1.5, [1, 2, 3, 4, 5, 6])
    np.testing.assert_allclose(s.as_vector(), [1, 2, 3, 4, 5, 6])
    assert s.time == 1.5


def test_simulate_from_config():
    traj = simulate_target(TargetConfig((0, 0, 0), (1, 0, 0)), TimeConfig(duration_s=5.0, dt_s=0.5))
    assert len(traj) == 11
    assert traj.positions[-1, 0] == pytest.approx(5.0)


@pytest.mark.parametrize("duration,dt", [(0, 1), (10, 0), (-1, 1)])
def test_invalid_time_params(duration, dt):
    with pytest.raises(ValueError):
        simulate_constant_velocity([0, 0, 0], [1, 0, 0], duration, dt)
