"""Constant-velocity and coordinated-turn target motion."""

import dataclasses

import numpy as np
import pytest

from config import DEFAULT_CONFIG, TargetConfig, TimeConfig
from models.state import TargetState, cv_transition_matrix
from simulation.target_motion import (
    simulate_constant_velocity,
    simulate_coordinated_turn,
    simulate_target,
    simulate_turn_schedule,
)


def test_turn_preserves_speed_and_vertical_rate():
    truth = simulate_coordinated_turn([3000.0, 3900.0, 600.0], [-25.0, -15.0, 1.5], 60.0, 0.1, 4.0)
    speeds = np.linalg.norm(truth.velocities, axis=1)
    np.testing.assert_allclose(speeds, np.linalg.norm([-25.0, -15.0, 1.5]), atol=1e-12)
    z_expected = 600.0 + 1.5 * truth.times  # vertical rate is untouched by the turn
    np.testing.assert_allclose(truth.positions[:, 2], z_expected, atol=1e-9)


def test_turn_radius_is_speed_over_rate_and_closes_the_loop():
    """Horizontal projection is a circle of radius v/omega; 360 deg returns to start."""
    speed, rate = 50.0, 4.0  # full circle in 90 s
    truth = simulate_coordinated_turn([0.0, 0.0, 0.0], [speed, 0.0, 0.0], 90.0, 0.05, rate)
    radius = speed / np.radians(rate)
    centre = truth.positions[0, :2] + np.array([0.0, radius])  # left of the Eastward velocity
    d = np.linalg.norm(truth.positions[:, :2] - centre, axis=1)
    np.testing.assert_allclose(d.mean(), radius, rtol=0.01)
    d0 = np.linalg.norm(truth.positions[:, :2] - truth.positions[0, :2], axis=1)
    k = int(np.argmin(np.where(truth.times > 10, d0, np.inf)))
    assert truth.times[k] == pytest.approx(360.0 / rate, abs=0.5)
    assert d0[k] < 5.0


def test_positive_rate_turns_left():
    """Right-hand rotation about Up: East velocity gains a North component."""
    truth = simulate_coordinated_turn([0.0, 0.0, 0.0], [50.0, 0.0, 0.0], 5.0, 0.1, 4.0)
    v5 = truth.velocities[-1]
    assert v5[0] < 50.0 and v5[1] > 0.0


def test_zero_turn_rate_dispatches_to_cv_model():
    tgt = dataclasses.replace(DEFAULT_CONFIG.target, turn_rate_deg_s=0.0)
    a = simulate_target(tgt, DEFAULT_CONFIG.time)
    b = simulate_constant_velocity(tgt.initial_position_m, tgt.velocity_mps, DEFAULT_CONFIG.time.duration_s, DEFAULT_CONFIG.time.dt_s)
    np.testing.assert_array_equal(a.states, b.states)


def test_turn_schedule_transits_without_loops():
    """An S-curve schedule makes monotone progress from A to B — no closed loops."""
    v = (-36.0, -21.0, 1.2)
    segs = ((150.0, 0.0), (30.0, 2.0), (120.0, 0.0), (25.0, -3.0), (275.0, 0.0))
    truth = simulate_turn_schedule([6000.0, 3000.0, 500.0], v, 600.0, 0.1, segs)
    A, B = truth.positions[0, :2], truth.positions[-1, :2]
    chord = np.linalg.norm(B - A)
    proj = (truth.positions[:, :2] - A) @ ((B - A) / chord)
    assert np.all(np.diff(proj) > -1e-6)  # never moves backwards along the A->B chord
    path = np.linalg.norm(np.diff(truth.positions[:, :2], axis=0), axis=1).sum()
    assert chord / path > 0.8  # mostly forward, no coiling
    np.testing.assert_allclose(np.linalg.norm(truth.velocities, axis=1), np.linalg.norm(v), atol=1e-12)


def test_turn_schedule_respects_segment_durations():
    """Heading changes exactly rate*duration per segment and holds straight afterwards."""
    truth = simulate_turn_schedule([0.0, 0.0, 0.0], [50.0, 0.0, 0.0], 100.0, 0.1, ((50.0, 2.0),))
    v_end = truth.velocities[-1]
    np.testing.assert_allclose(v_end, truth.velocities[int(60 / 0.1)], atol=1e-9)  # straight after schedule
    ang0 = np.arctan2(0.0, 50.0)
    assert np.degrees(np.arctan2(v_end[1], v_end[0]) - ang0) == pytest.approx(100.0, abs=0.5)
    assert abs(np.linalg.norm(v_end) - 50.0) < 1e-9


def test_turn_schedule_validation():
    with pytest.raises(ValueError):
        simulate_turn_schedule([0.0, 0.0, 0.0], [50.0, 0.0, 0.0], 10.0, 0.1, ((0.0, 2.0),))
    with pytest.raises(ValueError):
        simulate_turn_schedule([0.0, 0.0, 0.0], [50.0, 0.0, 0.0], 10.0, 0.1, ((10.0, float("nan")),))


def test_empty_schedule_matches_cv_model():
    tgt = dataclasses.replace(DEFAULT_CONFIG.target, turn_segments=())
    a = simulate_target(tgt, DEFAULT_CONFIG.time)
    b = simulate_constant_velocity(tgt.initial_position_m, tgt.velocity_mps, DEFAULT_CONFIG.time.duration_s, DEFAULT_CONFIG.time.dt_s)
    np.testing.assert_array_equal(a.states, b.states)


def test_non_finite_turn_rate_rejected():
    with pytest.raises(ValueError):
        simulate_coordinated_turn([0.0, 0.0, 0.0], [50.0, 0.0, 0.0], 10.0, 0.1, float("nan"))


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
