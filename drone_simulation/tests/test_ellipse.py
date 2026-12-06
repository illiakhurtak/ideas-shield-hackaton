"""3D elliptical-arc generation and orientation."""

import numpy as np
import pytest

from geometry.ellipse import Ellipse3D, generate_elliptical_arc, rotation_from_axes, rotation_from_euler


def _local_coords(points, center, R):
    return (points - center) @ R  # columns of R are u, v, w


def test_horizontal_ellipse():
    c = np.array([100.0, 200.0, 300.0])
    pts = generate_elliptical_arc(c, 50.0, 20.0, None, 0, 360, 361)
    assert pts.shape == (361, 3)
    np.testing.assert_allclose(pts[:, 2], 300.0)  # flat at centre height
    np.testing.assert_allclose(pts[0], c + [50, 0, 0], atol=1e-12)  # t=0 on +East major axis
    np.testing.assert_allclose(pts[90], c + [0, 20, 0], atol=1e-9)  # t=90 on +North minor axis
    np.testing.assert_allclose(pts[0], pts[-1], atol=1e-9)  # closed
    np.testing.assert_allclose(np.ptp(pts[:, 0]), 100.0, atol=1e-9)
    np.testing.assert_allclose(np.ptp(pts[:, 1]), 40.0, atol=1e-9)


def test_vertical_ellipse_via_roll():
    R = rotation_from_euler(roll_deg=90)
    e = Ellipse3D(np.zeros(3), 10.0, 4.0, R)
    np.testing.assert_allclose(e.normal, [0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(e.minor_axis, [0, 0, 1], atol=1e-12)
    pts = e.arc(0, 360, 100)
    np.testing.assert_allclose(pts[:, 1], 0.0, atol=1e-9)  # lies in East-Up plane
    assert pts[:, 2].max() == pytest.approx(4.0, abs=1e-3)


def test_vertical_ellipse_major_axis_up():
    R = rotation_from_axes(major_axis=[0, 0, 1], normal=[1, 0, 0])  # North-Up plane, tall
    pts = generate_elliptical_arc([0, 0, 0], 10.0, 3.0, R, 0, 360, 721)
    np.testing.assert_allclose(pts[:, 0], 0.0, atol=1e-9)
    assert np.ptp(pts[:, 2]) == pytest.approx(20.0, abs=1e-6)
    assert np.ptp(pts[:, 1]) == pytest.approx(6.0, abs=1e-6)


def test_arbitrary_rotation_planarity_and_equation():
    R = rotation_from_euler(37.0, -22.0, 61.0)
    c = np.array([1500.0, 2500.0, 900.0])
    a, b = 1800.0, 900.0
    pts = generate_elliptical_arc(c, a, b, R, -45, 300, 500)
    local = _local_coords(pts, c, R)
    np.testing.assert_allclose(local[:, 2], 0.0, atol=1e-8)  # planar
    np.testing.assert_allclose((local[:, 0] / a) ** 2 + (local[:, 1] / b) ** 2, 1.0, atol=1e-12)
    # Endpoints match requested parameters.
    np.testing.assert_allclose(local[0, :2], [a * np.cos(np.radians(-45)), b * np.sin(np.radians(-45))], atol=1e-8)
    np.testing.assert_allclose(local[-1, :2], [a * np.cos(np.radians(300)), b * np.sin(np.radians(300))], atol=1e-8)


def test_rotation_matrices_are_proper():
    for R in (rotation_from_euler(10, 20, 30), rotation_from_axes([1, 2, 3], [0, 0, 1])):
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0)


def test_rotation_from_axes_orthogonalises_major():
    R = rotation_from_axes(major_axis=[1, 0, 1], normal=[0, 0, 1])
    np.testing.assert_allclose(R[:, 0], [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(R[:, 2], [0, 0, 1], atol=1e-12)


def test_yaw_rotates_major_axis_east_to_north():
    e = Ellipse3D(np.zeros(3), 2.0, 1.0, rotation_from_euler(yaw_deg=90))
    np.testing.assert_allclose(e.major_axis, [0, 1, 0], atol=1e-12)


def test_reverse_arc_direction():
    fwd = generate_elliptical_arc([0, 0, 0], 2, 1, None, 0, 90, 10)
    rev = generate_elliptical_arc([0, 0, 0], 2, 1, None, 90, 0, 10)
    np.testing.assert_allclose(fwd, rev[::-1], atol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(semi_major=1.0, semi_minor=2.0),
        dict(semi_major=0.0, semi_minor=0.0),
        dict(semi_major=2.0, semi_minor=1.0, num_points=1),
        dict(semi_major=2.0, semi_minor=1.0, rotation=np.diag([1.0, 1.0, -1.0])),
    ],
)
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        generate_elliptical_arc(center=[0, 0, 0], **kwargs)


def test_rotation_from_axes_rejects_parallel():
    with pytest.raises(ValueError):
        rotation_from_axes([0, 0, 2], [0, 0, 1])
