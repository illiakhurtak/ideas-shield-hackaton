"""Radar simulator: geometry, noise statistics, detections, determinism."""

import numpy as np
import pytest

from config import MeasurementErrorConfig, RadarConfig
from models.radar_measurement import observations_to_arrays
from simulation.radar_simulator import RadarSimulator
from simulation.target_motion import simulate_constant_velocity

NOISE = MeasurementErrorConfig(range_m=5.0, azimuth_deg=0.3, elevation_deg=0.2, radial_velocity_mps=0.5)


def _traj(duration=100.0, dt=0.1):
    return simulate_constant_velocity([3000.0, 3900.0, 600.0], [-25.0, -15.0, 1.5], duration, dt)


def _errors(a):
    """measured - truth, azimuth difference wrapped to [-180, 180)."""
    err = a["measured"] - a["truth"]
    err[:, 1] = (err[:, 1] + 180) % 360 - 180
    return err


def _run(cfg, seed=0, traj=None):
    return observations_to_arrays(RadarSimulator(cfg, np.random.default_rng(seed)).simulate(traj or _traj()))


def test_noise_free_measurement_equals_truth():
    cfg = RadarConfig(noise=MeasurementErrorConfig(), detection_probability=1.0)
    a = _run(cfg)
    assert a["detected"].all()
    np.testing.assert_allclose(a["measured"], a["truth"], atol=1e-12)
    assert a["truth"][0, 0] == pytest.approx(np.linalg.norm([3000, 3900, 600]))


def test_scan_rate_and_timestamps():
    a = _run(RadarConfig(update_rate_hz=4.0), traj=_traj(10.0, 0.1))
    np.testing.assert_allclose(a["time"], np.arange(41) * 0.25)


def test_noise_statistics_match_config():
    cfg = RadarConfig(noise=NOISE, detection_probability=1.0, update_rate_hz=10.0, max_range_m=1e9)
    a = _run(cfg, traj=_traj(2000.0, 1.0))
    err = _errors(a)
    std = err.std(axis=0)
    np.testing.assert_allclose(std, [5.0, 0.3, 0.2, 0.5], rtol=0.05)
    assert np.all(np.abs(err.mean(axis=0)) < 4 * std / np.sqrt(len(err)))


def test_bias_shifts_mean():
    bias = MeasurementErrorConfig(range_m=20.0, azimuth_deg=0.5, elevation_deg=-0.2, radial_velocity_mps=1.0)
    cfg = RadarConfig(noise=NOISE, bias=bias, detection_probability=1.0, update_rate_hz=10.0, max_range_m=1e9)
    a = _run(cfg, traj=_traj(2000.0, 1.0))
    mean = _errors(a).mean(axis=0)
    np.testing.assert_allclose(mean, [20.0, 0.5, -0.2, 1.0], atol=0.1)


def test_missing_detections_fraction():
    a = _run(RadarConfig(detection_probability=0.7, update_rate_hz=10.0, max_range_m=1e9), traj=_traj(1000.0, 1.0))
    assert a["detected"].mean() == pytest.approx(0.7, abs=0.02)
    assert np.isnan(a["measured"][~a["detected"]]).all()


def test_max_range_blocks_detection():
    a = _run(RadarConfig(max_range_m=4000.0, detection_probability=1.0))
    beyond = a["truth"][:, 0] > 4000.0
    assert beyond.any() and (~beyond).any()
    assert not a["detected"][beyond].any()
    assert a["detected"][~beyond].all()


def test_deterministic_with_seed():
    cfg = RadarConfig(noise=NOISE, detection_probability=0.8)
    a, b, c = _run(cfg, seed=7), _run(cfg, seed=7), _run(cfg, seed=8)
    np.testing.assert_array_equal(a["detected"], b["detected"])
    np.testing.assert_array_equal(a["measured"], b["measured"])
    assert not np.array_equal(a["detected"], c["detected"]) or not np.allclose(
        np.nan_to_num(a["measured"]), np.nan_to_num(c["measured"])
    )


def test_angles_stay_in_valid_ranges():
    # Target crossing North (azimuth wrap 360 -> 0) with large angular noise.
    traj = simulate_constant_velocity([-500.0, 3000.0, 100.0], [10.0, 0.0, 0.0], 100.0, 0.5)
    cfg = RadarConfig(noise=MeasurementErrorConfig(azimuth_deg=5.0, elevation_deg=5.0), detection_probability=1.0)
    m = _run(cfg, traj=traj)["measured"]
    assert np.all((m[:, 1] >= 0) & (m[:, 1] < 360))
    assert np.all((m[:, 2] >= -90) & (m[:, 2] <= 90))


@pytest.mark.parametrize("kwargs", [dict(update_rate_hz=0.0), dict(detection_probability=1.5)])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        RadarSimulator(RadarConfig(**kwargs), np.random.default_rng())
