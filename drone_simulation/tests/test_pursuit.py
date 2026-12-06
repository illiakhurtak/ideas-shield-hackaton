"""Nose-camera view angle of pursuit arcs (camera geometry)."""

import numpy as np

from config import DEFAULT_CONFIG, InterceptorConfig
from simulation.interceptor import simulate_intercept
from visualization.plot_pursuit import view_angle

DEFAULT_TARGET_POS = DEFAULT_CONFIG.target.initial_position_m
DEFAULT_TARGET_VEL = DEFAULT_CONFIG.target.velocity_mps


def test_straight_collision_course_keeps_the_target_dead_ahead():
    res = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig())
    ang = view_angle(res, DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL)
    assert ang.max() < 6.0  # off-axis only by the lead-point vs current-target line angle
    assert np.ptp(ang) < 0.5  # constant: a collision course does not rotate


def test_heading_offset_starts_off_axis_and_decays():
    res = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig(heading_offset_deg=30.0))
    ang = view_angle(res, DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL)
    assert 25.0 < ang[0] < 40.0  # starts near the launch offset
    assert ang[-1] < 5.0  # PN pulls back onto the collision course
    assert ang[-1] < ang[0] - 10.0


def test_series_stops_before_the_target_passes_behind():
    res = simulate_intercept(DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL, InterceptorConfig())
    ang = view_angle(res, DEFAULT_TARGET_POS, DEFAULT_TARGET_VEL)
    assert len(ang) < len(res.trajectory)  # terminal overshoot sample dropped
    assert np.all(ang <= 90.0)  # never looks backward
