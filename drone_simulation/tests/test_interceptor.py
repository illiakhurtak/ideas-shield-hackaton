"""Proportional-navigation interceptor engagements."""

import dataclasses

import numpy as np
import pytest

from config import CHASE_CONFIG, CHASE_START_SITES, DEFAULT_CONFIG, InterceptorConfig
from estimation.kalman_filter import RadarTracker
from simulation.interceptor import InterceptorResult, lead_intercept_time, simulate_intercept
from simulation.radar_simulator import RadarSimulator
from simulation.target_motion import simulate_target

DEFAULT_TARGET_POS = DEFAULT_CONFIG.target.initial_position_m
DEFAULT_TARGET_VEL = DEFAULT_CONFIG.target.velocity_mps


def test_lead_intercept_time_known_value():
    # Target at (1000, 0, 0) crossing at 20 m/s; interceptor at 120 m/s:
    # t = 1000 / sqrt(120^2 - 20^2) = 1000 / sqrt(14000).
    t = lead_intercept_time([1000, 0, 0], [0, 20, 0], [0, 0, 0], 120.0)
    assert t == pytest.approx(1000.0 / np.sqrt(14000.0))


def test_lead_intercept_time_none_when_not_faster():
    assert lead_intercept_time([1000, 0, 0], [0, 20, 0], [0, 0, 0], 20.0) is None
    assert lead_intercept_time([1000, 0, 0], [0, 20, 0], [0, 0, 0], 10.0) is None


def test_lead_intercept_time_stationary_target():
    t = lead_intercept_time([300, 400, 0], [0, 0, 0], [0, 0, 0], 50.0)
    assert t == pytest.approx(10.0)


def test_lead_aim_is_a_straight_collision_course():
    """Perfect lead geometry: zero PN command and a miss within one integration step."""
    cfg = InterceptorConfig()
    res = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, cfg)
    t_lead = lead_intercept_time(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, cfg.launch_position_m, cfg.speed_mps)
    assert t_lead == pytest.approx(28.11, abs=0.2)
    assert res.intercept
    assert res.peak_lateral_accel_mps2 < 1e-6  # LOS does not rotate on a collision course
    # Closest approach is sampled discretely: miss <= closing rate * dt.
    assert res.miss_distance_m <= cfg.speed_mps * cfg.guidance_dt_s + 1e-9
    assert res.intercept_time == pytest.approx(t_lead, abs=cfg.guidance_dt_s)
    # Straight flight: every position is on the launch -> intercept line.
    line = res.trajectory.positions[-1] - res.trajectory.positions[0]
    dev = np.linalg.norm(
        np.cross(line / np.linalg.norm(line), res.trajectory.positions - res.trajectory.positions[0]), axis=1
    )
    assert dev.max() == pytest.approx(0.0, abs=1e-6)


def test_boresight_aim_pulls_the_lead():
    """Boresight launch: PN curves the flight and still hits a crossing target."""
    cfg = dataclasses.replace(
        InterceptorConfig(launch_position_m=(0.0, 0.0, 0.0)), initial_heading="target"
    )
    res = simulate_intercept([2000, 500, 500], [-20.0, 25.0, 0.0], cfg)
    assert res.intercept
    assert res.miss_distance_m < 15.0
    assert res.peak_lateral_accel_mps2 > 1.0  # guidance actually commanded something
    # Curvature from the boresight launch barely lengthens a 4.7x-speed flight.
    t_lead = lead_intercept_time([2000, 500, 500], [-20.0, 25.0, 0.0], cfg.launch_position_m, cfg.speed_mps)
    assert res.intercept_time == pytest.approx(t_lead, abs=0.5)


def test_speed_is_preserved():
    res = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig(initial_heading="target"))
    speeds = np.linalg.norm(res.trajectory.velocities, axis=1)
    np.testing.assert_allclose(speeds, res.config.speed_mps, atol=1e-9)


def test_command_is_perpendicular_to_velocity():
    """Pure PN commands zero along-track acceleration: a_cmd . v = 0."""
    res = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig(initial_heading="target"))
    v = res.trajectory.velocities
    a = res.command
    active = np.linalg.norm(a, axis=1) > 0.0  # terminal samples carry a zero command
    assert active.any()  # the engagement actually commanded something
    np.testing.assert_allclose(np.sum(a[active] * v[active], axis=1), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), res.config.speed_mps, atol=1e-9)


def test_command_respects_acceleration_limit():
    cfg = InterceptorConfig(initial_heading="target", max_lateral_accel_mps2=10.0, capture_radius_m=100.0)
    res = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, cfg)
    assert res.peak_lateral_accel_mps2 <= 10.0 + 1e-9
    assert res.lateral_accel.max() <= 10.0 + 1e-9


def test_no_intercept_when_target_recedes_out_of_time():
    # Lead solution exists (500 s) but exceeds max_flight_time_s -> timeout, no intercept.
    cfg = InterceptorConfig(speed_mps=40.0, max_flight_time_s=120.0)
    res = simulate_intercept([0, 5000, 0], [0, 30.0, 0], cfg)
    assert not res.intercept
    assert res.intercept_time is None
    assert 3000.0 < res.miss_distance_m < 5000.0
    assert len(res.trajectory) == 12001  # full flight flown


def test_perigee_terminates_a_missed_engagement():
    # Severely accel-limited boresight flight past a fast crossing target.
    cfg = InterceptorConfig(
        initial_heading="target", speed_mps=130.0, max_lateral_accel_mps2=2.0,
        max_flight_time_s=60.0, capture_radius_m=25.0,
    )
    res = simulate_intercept([1500, 800, 400], [-60.0, 0.0, 0.0], cfg)
    assert not res.intercept
    assert res.intercept_time is None
    assert res.miss_distance_m > cfg.capture_radius_m
    assert res.trajectory.times[-1] < cfg.max_flight_time_s  # stopped at perigee
    assert res.range_to_target[-1] > res.miss_distance_m  # range was increasing again


def test_launch_delay_shifts_start():
    delay = 10.0
    cfg = InterceptorConfig(launch_delay_s=delay)
    res = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, cfg)
    assert res.trajectory.times[0] == pytest.approx(delay)
    p_t = np.asarray(DEFAULT_TARGET_POS) + np.asarray(DEFAULT_TARGET_VEL) * delay
    assert res.range_to_target[0] == pytest.approx(np.linalg.norm(p_t))


def test_zero_heading_offset_is_the_plain_lead_flight():
    straight = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig())
    off0 = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig(heading_offset_deg=0.0))
    np.testing.assert_array_equal(straight.trajectory.states, off0.trajectory.states)


def _bow(positions: np.ndarray) -> np.ndarray:
    """Perpendicular distance of every sample from the launch -> endpoint chord."""
    chord = positions[-1] - positions[0]
    chord = chord / np.linalg.norm(chord)
    return np.linalg.norm(np.cross(chord, positions - positions[0]), axis=1)


@pytest.mark.parametrize("axis", ["lateral", "vertical"])
@pytest.mark.parametrize("deg", [20.0, 60.0])
def test_heading_offset_bends_the_flight_into_a_pursuit_arc(axis, deg):
    """An offset launch turns the straight collision course into a curved chase."""
    cfg = InterceptorConfig(heading_offset_deg=deg, heading_offset_axis=axis)
    res = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, cfg)
    assert res.intercept
    assert res.miss_distance_m <= cfg.capture_radius_m
    assert res.peak_lateral_accel_mps2 > 0.1  # guidance actually bends the flight
    assert _bow(res.trajectory.positions).max() > 100.0  # clearly curved, not a straight chase
    np.testing.assert_allclose(
        np.linalg.norm(res.trajectory.velocities, axis=1), cfg.speed_mps, atol=1e-9
    )


def test_heading_offset_sign_mirrors_the_arc():
    right = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig(heading_offset_deg=30.0))
    left = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig(heading_offset_deg=-30.0))
    assert right.intercept and left.intercept
    assert right.intercept_time == pytest.approx(left.intercept_time, abs=0.5)
    side_r = np.cross(
        (right.trajectory.positions[-1] - right.trajectory.positions[0]) / np.linalg.norm(
            right.trajectory.positions[-1] - right.trajectory.positions[0]
        ),
        [0.0, 0.0, 1.0],
    )
    s_r = (right.trajectory.positions - right.trajectory.positions[0]) @ side_r
    s_l = (left.trajectory.positions - left.trajectory.positions[0]) @ side_r
    assert np.sign(s_r[np.argmax(np.abs(s_r))]) == -np.sign(s_l[np.argmax(np.abs(s_l))])


def test_engagement_is_deterministic():
    a = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig())
    b = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig())
    np.testing.assert_array_equal(a.trajectory.states, b.trajectory.states)
    assert a.miss_distance_m == b.miss_distance_m


def test_result_position_at_intercept():
    res = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig())
    p = res.intercept_position
    assert p is not None
    # The interceptor position at closest approach is within miss distance of the target.
    target_at_hit = np.asarray(DEFAULT_TARGET_POS) + np.asarray(DEFAULT_TARGET_VEL) * res.intercept_time
    assert np.linalg.norm(p - target_at_hit) == pytest.approx(res.miss_distance_m, abs=1e-6)


@pytest.mark.parametrize(
    "overrides",
    [
        {"speed_mps": 0.0},
        {"speed_mps": -1.0},
        {"nav_constant": 0.0},
        {"max_lateral_accel_mps2": 0.0},
        {"guidance_dt_s": 0.0},
        {"max_flight_time_s": -1.0},
        {"capture_radius_m": -1.0},
        {"launch_delay_s": -1.0},
        {"initial_heading": "sideways"},
        {"heading_offset_deg": float("nan")},
        {"heading_offset_axis": "diagonal"},
    ],
)
def test_invalid_config(overrides):
    cfg = dataclasses.replace(InterceptorConfig(), **overrides)
    with pytest.raises(ValueError):
        simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, cfg)


def test_lead_aim_requires_speed_advantage():
    cfg = InterceptorConfig(speed_mps=10.0, initial_heading="lead")  # target flies 29 m/s
    with pytest.raises(ValueError):
        simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, cfg)


def test_disabled_interceptor_runs_radar_only_pipeline():
    """The wired-up pipeline honours interceptor.enabled=False."""
    import main

    cfg = dataclasses.replace(DEFAULT_CONFIG, interceptor=dataclasses.replace(DEFAULT_CONFIG.interceptor, enabled=False))
    result = main.run(cfg)
    assert result.interceptor is None


def test_chase_scenario_overtakes_from_astern():
    """CHASE_CONFIG launches from the ground astern and catches the target along its own direction."""
    assert CHASE_CONFIG.interceptor.launch_position_m[2] == 0.0  # ground launch
    p_t0 = np.asarray(DEFAULT_TARGET_POS) + np.asarray(DEFAULT_TARGET_VEL) * CHASE_CONFIG.interceptor.launch_delay_s
    assert float(np.dot(CHASE_CONFIG.interceptor.launch_position_m - p_t0, DEFAULT_TARGET_VEL)) < 0  # starts astern
    res = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, CHASE_CONFIG.interceptor)
    assert res.intercept
    assert res.miss_distance_m <= CHASE_CONFIG.interceptor.capture_radius_m
    k = int(np.argmin(res.range_to_target))
    v_i = res.trajectory.velocities[k] / np.linalg.norm(res.trajectory.velocities[k])
    v_t = np.asarray(DEFAULT_TARGET_VEL) / np.linalg.norm(DEFAULT_TARGET_VEL)
    assert float(v_i @ v_t) > 0.9  # final approach along the target's motion: a chase, not head-on


def test_chase_pipeline_runs_end_to_end():
    """The full radar + KF pipeline handles the tail-chase scenario."""
    import main

    result = main.run(CHASE_CONFIG)
    assert result.interceptor is not None
    assert result.interceptor.intercept


def test_intercept_turning_target():
    """Guidance reading the true state each step still hits a turning target."""
    truth = simulate_target(dataclasses.replace(DEFAULT_CONFIG.target, turn_rate_deg_s=4.0), DEFAULT_CONFIG.time)
    cfg = InterceptorConfig(capture_radius_m=2.0)
    res = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, cfg, target_trajectory=truth)
    assert res.intercept
    assert res.miss_distance_m <= cfg.capture_radius_m
    assert res.peak_lateral_accel_mps2 > 0.1  # the straight-line lead no longer suffices


def test_trajectory_guidance_matches_analytic_on_straight_target():
    """Feeding a straight truth via the trajectory reproduces the analytic flight."""
    truth = simulate_target(DEFAULT_CONFIG.target, DEFAULT_CONFIG.time)
    cfg = InterceptorConfig()
    via_traj = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, cfg, target_trajectory=truth)
    analytic = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, cfg)
    assert via_traj.intercept and analytic.intercept
    assert abs(via_traj.miss_distance_m - analytic.miss_distance_m) < 0.1
    assert via_traj.intercept_time == pytest.approx(analytic.intercept_time, abs=0.05)


def test_transit_pipeline_hits_manoeuvring_target():
    """Full radar+KF+interceptor pipeline against a 150 km/h dog-leg A-to-B transit."""
    import main

    cfg = dataclasses.replace(
        DEFAULT_CONFIG,
        time=dataclasses.replace(DEFAULT_CONFIG.time, duration_s=600.0),
        target=dataclasses.replace(
            DEFAULT_CONFIG.target,
            initial_position_m=(6000.0, 3000.0, 500.0),
            velocity_mps=(-36.0, -21.0, 1.2),
            turn_segments=((150.0, 0.0), (30.0, 2.0), (120.0, 0.0), (25.0, -3.0), (275.0, 0.0)),
        ),
    )
    result = main.run(cfg)
    assert result.interceptor is not None
    assert result.interceptor.intercept


def _default_track():
    """KF track of the default straight scenario (same seed as the pipeline)."""
    truth = simulate_target(DEFAULT_CONFIG.target, DEFAULT_CONFIG.time)
    rng = np.random.default_rng(DEFAULT_CONFIG.seed)
    obs = RadarSimulator(DEFAULT_CONFIG.radar, rng).simulate(truth)
    track = RadarTracker(DEFAULT_CONFIG.kalman, DEFAULT_CONFIG.radar.position_m, DEFAULT_CONFIG.radar.noise).run(obs)
    return truth, track


def test_track_state_prediction_is_causal():
    """Between scans the guidance predicts forward; it never sees the future."""
    from simulation.interceptor import _track_state_at

    _, track = _default_track()
    cue_p, cue_v = np.zeros(3), np.array([30.0, 0.0, 0.0])
    t_mid = float(track.times[5]) + 0.25  # between scan 5 and scan 6
    p, v = _track_state_at(track, t_mid, cue_p, cue_v)
    np.testing.assert_allclose(p, track.states[5][:3] + track.states[5][3:] * (t_mid - track.times[5]), atol=1e-9)
    np.testing.assert_allclose(v, track.states[5][3:])
    p_before, _ = _track_state_at(track, float(track.times[0]) - 1.0, cue_p, cue_v)  # pre-detection: cue only
    np.testing.assert_allclose(p_before, cue_v * (float(track.times[0]) - 1.0))


def test_track_guided_intercept_straight_target():
    """Radar+KF guidance degrades the miss from sub-metre to metres but stays inside capture."""
    truth, track = _default_track()
    res_truth = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig(), target_trajectory=truth)
    res_track = simulate_intercept(
        DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig(), target_trajectory=truth, target_track=track
    )
    assert res_truth.intercept and res_track.intercept
    assert res_track.miss_distance_m > res_truth.miss_distance_m  # sensor noise costs accuracy
    assert 1.0 < res_track.miss_distance_m < 25.0                 # measured ~8.3 m


def test_track_guidance_fails_manoeuvring_target_at_default_capture():
    """The headline result: track-guided intercept of a turning target misses the 25 m capture."""
    turning = dataclasses.replace(DEFAULT_CONFIG.target,
        turn_segments=((6.0, 0.0), (12.0, 4.0), (8.0, 0.0), (10.0, -3.0), (84.0, 0.0)))
    truth = simulate_target(turning, DEFAULT_CONFIG.time)
    rng = np.random.default_rng(DEFAULT_CONFIG.seed)
    obs = RadarSimulator(DEFAULT_CONFIG.radar, rng).simulate(truth)
    track = RadarTracker(DEFAULT_CONFIG.kalman, DEFAULT_CONFIG.radar.position_m, DEFAULT_CONFIG.radar.noise).run(obs)
    res_track = simulate_intercept(
        DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig(), target_trajectory=truth, target_track=track
    )
    assert res_track.miss_distance_m > 25.0   # measured ~34.8 m: filter lag during the turn

def test_pipeline_rejects_unknown_guidance_source():
    import main

    bad = dataclasses.replace(DEFAULT_CONFIG,
        interceptor=dataclasses.replace(DEFAULT_CONFIG.interceptor, guidance_source="magic"))
    with pytest.raises(ValueError):
        main.run(bad)


def test_chase_start_sites_all_hit_from_ground():
    """Every named launch site is ground level, astern, and still intercepts."""
    assert len(CHASE_START_SITES) == 5
    for site in CHASE_START_SITES.values():
        assert site[2] == 0.0  # ground launch
        assert float(np.dot(np.asarray(site) - np.asarray(DEFAULT_TARGET_POS), DEFAULT_TARGET_VEL)) < 0  # astern
        cfg = dataclasses.replace(CHASE_CONFIG.interceptor, launch_position_m=site)
        res = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, cfg)
        assert res.intercept
        assert res.miss_distance_m <= cfg.capture_radius_m
