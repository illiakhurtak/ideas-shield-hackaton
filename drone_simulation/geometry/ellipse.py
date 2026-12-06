"""Standalone 3D elliptical-arc generator.

An ellipse is defined in a local orthonormal frame ``(u, v, w)``:

* ``u`` - direction of the semi-major axis ``a``
* ``v`` - direction of the semi-minor axis ``b``
* ``w`` - unit normal of the ellipse plane (``u × v``)

A point at parameter ``t`` (eccentric anomaly) is::

    P(t) = C + R @ [a cos t, b sin t, 0]

where ``R = [u v w]`` (columns) rotates the local frame into ENU and ``C`` is
the centre. ``t`` increases counter-clockwise when looking down ``-w``
(i.e. from the ``+w`` side), going from ``+u`` towards ``+v``.

Three ways to build ``R`` are provided:

* identity - horizontal ellipse, major axis East, normal Up;
* :func:`rotation_from_euler` - intrinsic Z-Y-X (yaw, pitch, roll);
* :func:`rotation_from_axes` - explicit major-axis direction and normal.

This module has no dependency on the radar/target simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

FloatArray = NDArray[np.float64]


def rotation_from_euler(yaw_deg: float = 0.0, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> FloatArray:
    """Rotation matrix from intrinsic Z-Y-X Euler angles (degrees).

    Applied in order: yaw about Up (Z), pitch about the new Y, roll about the
    new X. Positive yaw rotates East towards North (right-hand rule about Up),
    which is the *opposite* sense of radar azimuth.

    Examples:
        ``rotation_from_euler()`` -> horizontal ellipse (normal = Up).
        ``rotation_from_euler(roll_deg=90)`` -> vertical ellipse in the
        East-Up plane (normal = -North).
    """
    return Rotation.from_euler("ZYX", [yaw_deg, pitch_deg, roll_deg], degrees=True).as_matrix()


def rotation_from_axes(major_axis: ArrayLike, normal: ArrayLike) -> FloatArray:
    """Rotation matrix whose columns are (major, minor, normal) unit vectors.

    Args:
        major_axis: Desired direction of the semi-major axis (any length).
        normal: Desired ellipse-plane normal. The component of
            ``major_axis`` along ``normal`` is removed (Gram-Schmidt), so
            they need not be exactly orthogonal, only non-parallel.

    Raises:
        ValueError: If either vector is zero or they are parallel.
    """
    n = np.asarray(normal, dtype=float)
    m = np.asarray(major_axis, dtype=float)
    n_norm = np.linalg.norm(n)
    if n_norm < 1e-12:
        raise ValueError("normal must be non-zero")
    w = n / n_norm
    m_perp = m - (m @ w) * w
    m_norm = np.linalg.norm(m_perp)
    if m_norm < 1e-12:
        raise ValueError("major_axis must be non-zero and not parallel to normal")
    u = m_perp / m_norm
    v = np.cross(w, u)
    return np.column_stack([u, v, w])


@dataclass(frozen=True)
class Ellipse3D:
    """A 3D ellipse: centre, semi-axes and orientation.

    Attributes:
        center: Centre ``(3,)`` in ENU [m].
        semi_major: Semi-major axis a [m].
        semi_minor: Semi-minor axis b [m], ``0 < b <= a``.
        rotation: ``(3, 3)`` proper rotation, columns = (u, v, w).
    """

    center: FloatArray
    semi_major: float
    semi_minor: float
    rotation: FloatArray

    def __post_init__(self) -> None:
        if not (self.semi_major > 0 and self.semi_minor > 0):
            raise ValueError("semi-axes must be positive")
        if self.semi_minor > self.semi_major:
            raise ValueError("semi_minor must not exceed semi_major")
        R = np.asarray(self.rotation, dtype=float)
        if R.shape != (3, 3) or not np.allclose(R.T @ R, np.eye(3), atol=1e-9) or np.linalg.det(R) < 0:
            raise ValueError("rotation must be a proper 3x3 rotation matrix")
        object.__setattr__(self, "rotation", R)
        object.__setattr__(self, "center", np.asarray(self.center, dtype=float).reshape(3))

    @property
    def major_axis(self) -> FloatArray:
        """Unit vector along the semi-major axis."""
        return self.rotation[:, 0]

    @property
    def minor_axis(self) -> FloatArray:
        """Unit vector along the semi-minor axis."""
        return self.rotation[:, 1]

    @property
    def normal(self) -> FloatArray:
        """Unit normal of the ellipse plane."""
        return self.rotation[:, 2]

    def point(self, t_rad: ArrayLike) -> FloatArray:
        """Point(s) on the ellipse at eccentric anomaly ``t`` (radians)."""
        t = np.asarray(t_rad, dtype=float)
        local = np.stack([self.semi_major * np.cos(t), self.semi_minor * np.sin(t), np.zeros_like(t)], axis=-1)
        return local @ self.rotation.T + self.center

    def arc(self, start_deg: float, end_deg: float, num_points: int) -> FloatArray:
        """Sample an arc from ``start_deg`` to ``end_deg`` (inclusive).

        ``end_deg < start_deg`` traverses the arc in the opposite direction;
        spans beyond 360 deg wrap around the ellipse.

        Returns:
            Array ``(num_points, 3)`` of ENU coordinates.
        """
        if num_points < 2:
            raise ValueError("num_points must be >= 2")
        t = np.radians(np.linspace(start_deg, end_deg, num_points))
        return self.point(t)


def generate_elliptical_arc(
    center: ArrayLike,
    semi_major: float,
    semi_minor: float,
    rotation: ArrayLike | None = None,
    start_deg: float = 0.0,
    end_deg: float = 360.0,
    num_points: int = 100,
) -> FloatArray:
    """Convenience wrapper: build an :class:`Ellipse3D` and sample an arc.

    Args:
        center: Ellipse centre ``(3,)`` [m].
        semi_major: Semi-major axis a [m].
        semi_minor: Semi-minor axis b [m].
        rotation: ``(3, 3)`` rotation (columns u, v, w). ``None`` = horizontal
            ellipse with major axis along East.
        start_deg: Start parameter [deg].
        end_deg: End parameter [deg].
        num_points: Number of points (>= 2).

    Returns:
        ``(num_points, 3)`` array of ENU points.
    """
    R = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    ellipse = Ellipse3D(np.asarray(center, dtype=float), float(semi_major), float(semi_minor), R)
    return ellipse.arc(start_deg, end_deg, num_points)
