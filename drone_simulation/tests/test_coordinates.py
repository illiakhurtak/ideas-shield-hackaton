"""Cartesian <-> radar spherical transformations."""

import numpy as np
import pytest

from geometry.coordinates import (
    cartesian_to_radar,
    enu_to_spherical,
    radar_measurement_function,
    radar_measurement_jacobian,
    radar_to_cartesian,
    radial_velocity,
    spherical_to_enu,
    spherical_to_enu_jacobian,
    wrap_angle_deg,
    wrap_angle_rad_pi,
)


@pytest.mark.parametrize(
    "vec, expected",
    [
        ((1000, 0, 0), (1000, 90, 0)),  # due East
        ((0, 1000, 0), (1000, 0, 0)),  # due North
        ((-1000, 0, 0), (1000, 270, 0)),  # due West
        ((0, -1000, 0), (1000, 180, 0)),  # due South
        ((0, 0, 500), (500, 0, 90)),  # zenith
        ((0, 0, -500), (500, 0, -90)),  # nadir
        ((1000, 1000, 0), (np.sqrt(2) * 1000, 45, 0)),  # NE
        ((0, 1000, 1000), (np.sqrt(2) * 1000, 0, 45)),  # N, 45 deg up
    ],
)
def test_cartesian_to_spherical_known_values(vec, expected):
    r, az, el = enu_to_spherical(np.array(vec, float))
    np.testing.assert_allclose([r, az, el], expected, atol=1e-9)


@pytest.mark.parametrize(
    "sph, expected",
    [
        ((1000, 90, 0), (1000, 0, 0)),
        ((1000, 0, 0), (0, 1000, 0)),
        ((1000, 180, 0), (0, -1000, 0)),
        ((1000, 0, 90), (0, 0, 1000)),
        ((2000, 270, 30), (-2000 * np.cos(np.pi / 6), 0, 1000)),
    ],
)
def test_spherical_to_cartesian_known_values(sph, expected):
    np.testing.assert_allclose(spherical_to_enu(*sph), expected, atol=1e-9)


def test_round_trip_random_points():
    rng = np.random.default_rng(0)
    pts = rng.uniform(-10_000, 10_000, size=(1000, 3))
    r, az, el = enu_to_spherical(pts)
    assert np.all((az >= 0) & (az < 360))
    assert np.all((el >= -90) & (el <= 90))
    np.testing.assert_allclose(spherical_to_enu(r, az, el), pts, atol=1e-7)


def test_radar_offset_position_round_trip():
    radar = np.array([100.0, -200.0, 50.0])
    target = np.array([3000.0, 3900.0, 600.0])
    r, az, el, _ = cartesian_to_radar(target, np.zeros(3), radar)
    np.testing.assert_allclose(radar_to_cartesian(r, az, el, radar), target, atol=1e-9)
    assert r == pytest.approx(np.linalg.norm(target - radar))


def test_radial_velocity_sign_convention():
    p = np.array([1000.0, 0.0, 0.0])
    assert radial_velocity(p, [10.0, 0, 0]) == pytest.approx(10.0)  # receding -> positive
    assert radial_velocity(p, [-10.0, 0, 0]) == pytest.approx(-10.0)  # approaching -> negative
    assert radial_velocity(p, [0, 10.0, 0]) == pytest.approx(0.0)  # tangential
    assert radial_velocity(np.zeros(3), [1.0, 1, 1]) == 0.0  # degenerate


def test_radial_velocity_equals_numerical_range_rate():
    p0, v = np.array([3000.0, 3900.0, 600.0]), np.array([-25.0, -15.0, 1.5])
    h = 1e-4
    numerical = (np.linalg.norm(p0 + v * h) - np.linalg.norm(p0 - v * h)) / (2 * h)
    assert radial_velocity(p0, v) == pytest.approx(numerical, rel=1e-8)


def test_vectorised_shapes():
    pts = np.ones((4, 5, 3))
    r, az, el = enu_to_spherical(pts)
    assert r.shape == az.shape == el.shape == (4, 5)
    assert spherical_to_enu(r, az, el).shape == (4, 5, 3)


def test_angle_wrapping():
    np.testing.assert_allclose(wrap_angle_deg([-10, 360, 725]), [350, 0, 5])
    np.testing.assert_allclose(wrap_angle_rad_pi([3 * np.pi / 2, -3 * np.pi / 2]), [-np.pi / 2, np.pi / 2])


def _numeric_jacobian(f, x, eps=1e-6):
    x = np.asarray(x, float)
    f0 = f(x)
    J = np.zeros((f0.size, x.size))
    for i in range(x.size):
        dx = np.zeros_like(x)
        dx[i] = eps
        J[:, i] = (f(x + dx) - f(x - dx)) / (2 * eps)
    return J


def test_spherical_to_enu_jacobian_matches_numeric():
    x = np.array([4000.0, np.radians(37.0), np.radians(8.0)])
    f = lambda s: spherical_to_enu(s[0], np.degrees(s[1]), np.degrees(s[2]))  # noqa: E731
    np.testing.assert_allclose(spherical_to_enu_jacobian(*x), _numeric_jacobian(f, x), rtol=1e-6, atol=1e-6)


def test_measurement_jacobian_matches_numeric():
    radar = np.array([10.0, -20.0, 5.0])
    state = np.array([3000.0, 3900.0, 600.0, -25.0, -15.0, 1.5])
    f = lambda s: radar_measurement_function(s, radar)  # noqa: E731
    np.testing.assert_allclose(
        radar_measurement_jacobian(state, radar), _numeric_jacobian(f, state), rtol=1e-5, atol=1e-9
    )
