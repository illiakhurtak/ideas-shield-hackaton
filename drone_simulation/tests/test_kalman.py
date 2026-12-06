"""Kalman filter mechanics and estimation accuracy on synthetic data."""

import dataclasses

import numpy as np
import pytest

from config import KalmanConfig, MeasurementErrorConfig, RadarConfig
from estimation.evaluation import compute_estimation_errors
from estimation.kalman_filter import KalmanFilter, RadarTracker, cwna_process_noise
from geometry.coordinates import radar_to_cartesian
from models.radar_measurement import observations_to_arrays
from simulation.radar_simulator import RadarSimulator
from simulation.target_motion import simulate_coordinated_turn, simulate_constant_velocity

NOISE = MeasurementErrorConfig(range_m=5.0, azimuth_deg=0.3, elevation_deg=0.3, radial_velocity_mps=0.5)


def test_process_noise_is_symmetric_psd():
    Q = cwna_process_noise(0.5, 2.0)
    np.testing.assert_allclose(Q, Q.T)
    assert np.all(np.linalg.eigvalsh(Q) > -1e-12)
    assert Q[0, 0] == pytest.approx(2.0 * 0.5**3 / 3)
    assert Q[0, 3] == pytest.approx(2.0 * 0.5**2 / 2)


def test_predict_propagates_mean_and_grows_covariance():
    kf = KalmanFilter([0, 0, 0, 1, 2, 3], np.eye(6), process_noise_psd=0.1)
    kf.predict(2.0)
    np.testing.assert_allclose(kf.x, [2, 4, 6, 1, 2, 3])
    assert np.all(np.diag(kf.P) > 1.0)


def test_linear_kf_converges_on_noise_free_positions():
    """Noise-free position fixes -> both position and velocity recovered."""
    v = np.array([-25.0, -15.0, 1.5])
    p0 = np.array([3000.0, 3900.0, 600.0])
    kf = KalmanFilter(np.r_[p0 + 50, 0, 0, 0], np.diag([1e4] * 3 + [1e3] * 3), process_noise_psd=1e-6)
    H = np.hstack([np.eye(3), np.zeros((3, 3))])
    for k in range(1, 200):
        kf.predict(0.5)
        kf.update(p0 + v * 0.5 * k, H, 1e-4 * np.eye(3))
    np.testing.assert_allclose(kf.x[3:], v, atol=1e-2)
    np.testing.assert_allclose(kf.x[:3], p0 + v * 0.5 * 199, atol=1e-2)


def _scenario(mode, seed=1, radar_cfg=None):
    truth = simulate_constant_velocity([3000.0, 3900.0, 600.0], [-25.0, -15.0, 1.5], 120.0, 0.1)
    radar_cfg = radar_cfg or RadarConfig(noise=NOISE, detection_probability=0.9)
    obs = RadarSimulator(radar_cfg, np.random.default_rng(seed)).simulate(truth)
    tracker = RadarTracker(KalmanConfig(mode=mode), radar_cfg.position_m, radar_cfg.noise)
    track = tracker.run(obs)
    return truth, obs, track, compute_estimation_errors(track, truth)


def test_cv_filter_lags_on_turning_target():
    """A constant-velocity filter lags a 4 deg/s turn by an order of magnitude."""
    truth = simulate_coordinated_turn([3000.0, 3900.0, 600.0], [-25.0, -15.0, 1.5], 120.0, 0.1, 4.0)
    radar_cfg = RadarConfig(noise=NOISE, detection_probability=0.9)
    obs = RadarSimulator(radar_cfg, np.random.default_rng(1)).simulate(truth)
    track = RadarTracker(KalmanConfig(mode="ekf"), radar_cfg.position_m, radar_cfg.noise).run(obs)
    err_turn = compute_estimation_errors(track, truth)
    _, _, _, err_straight = _scenario("ekf")
    rmse_turn = err_turn.rmse(after_s=10.0)[0]
    rmse_straight = err_straight.rmse(after_s=10.0)[0]
    assert rmse_turn > 3.0 * rmse_straight  # measured: ~73 m vs ~7.5 m


@pytest.mark.parametrize("mode", ["converted", "ekf"])
def test_filter_beats_raw_measurements(mode):
    truth, obs, track, err = _scenario(mode)
    a = observations_to_arrays(obs)
    det = a["detected"]
    raw = radar_to_cartesian(*a["measured"][det, :3].T, [0, 0, 0])
    raw_rmse = np.sqrt(np.mean(np.sum((raw - truth.interpolate(a["time"][det])[:, :3]) ** 2, axis=1)))

    pos_rmse, vel_rmse = err.rmse(after_s=20.0)
    assert pos_rmse < 0.5 * raw_rmse, (pos_rmse, raw_rmse)
    assert vel_rmse < 1.5
    assert err.position_error_norm[-1] < 15.0


@pytest.mark.parametrize("mode", ["converted", "ekf"])
def test_filter_is_statistically_consistent(mode):
    """Average NEES over Monte-Carlo runs should be near the state dimension (6)."""
    nees = [np.mean(_scenario(mode, seed=s)[3].nees[40:]) for s in range(10)]
    assert 2.0 < np.mean(nees) < 12.0


def test_missed_scans_are_coasted():
    truth, obs, track, _ = _scenario("ekf")
    n_missed_after_init = sum(1 for o in obs if not o.detected and o.timestamp > track.times[0])
    assert (~track.updated).sum() == n_missed_after_init
    assert np.isnan(track.nis[~track.updated]).all()


def test_no_detections_gives_empty_track():
    cfg = RadarConfig(noise=NOISE, max_range_m=100.0)
    truth = simulate_constant_velocity([3000.0, 3900.0, 600.0], [-25.0, -15.0, 1.5], 10.0, 0.1)
    obs = RadarSimulator(cfg, np.random.default_rng(0)).simulate(truth)
    track = RadarTracker(KalmanConfig(), cfg.position_m, cfg.noise).run(obs)
    assert len(track.times) == 0 and track.states.shape == (0, 6)


def test_ekf_handles_azimuth_wrap_through_north():
    """Target crossing azimuth 0/360 must not produce a 2*pi innovation jump."""
    truth = simulate_constant_velocity([-800.0, 3000.0, 300.0], [20.0, 0.0, 0.0], 80.0, 0.1)
    cfg = RadarConfig(noise=NOISE, detection_probability=1.0)
    obs = RadarSimulator(cfg, np.random.default_rng(3)).simulate(truth)
    track = RadarTracker(KalmanConfig(mode="ekf"), cfg.position_m, cfg.noise).run(obs)
    err = compute_estimation_errors(track, truth)
    assert err.position_error_norm[20:].max() < 30.0


def test_deterministic_end_to_end():
    a = _scenario("ekf", seed=5)[2]
    b = _scenario("ekf", seed=5)[2]
    np.testing.assert_array_equal(a.states, b.states)


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        RadarTracker(dataclasses.replace(KalmanConfig(), mode="ukf"), [0, 0, 0], NOISE)
