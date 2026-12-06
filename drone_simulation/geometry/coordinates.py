"""Coordinate transformations between ENU Cartesian and radar spherical frames.

Conventions (used consistently throughout the project)
-------------------------------------------------------
* ENU: x = East, y = North, z = Up, metres.
* Range ``r``: Euclidean distance from the radar to the target [m].
* Azimuth ``az``: angle in the horizontal plane measured from North (+y)
  clockwise towards East (+x). Public functions use degrees in [0, 360).
* Elevation ``el``: angle above the horizontal plane, [-90, 90] degrees.
* Radial velocity ``r_dot``: d(range)/dt = (Δp · Δv) / r [m/s];
  positive when the target recedes from the radar.

Hence, for a relative position Δp = (dx, dy, dz)::

    r  = sqrt(dx² + dy² + dz²)
    az = atan2(dx, dy)                  # note: (East, North) order
    el = atan2(dz, sqrt(dx² + dy²))

    dx = r cos(el) sin(az)
    dy = r cos(el) cos(az)
    dz = r sin(el)

Singularities: azimuth is undefined when the horizontal distance is zero
(target directly above/below the radar) and every angle is undefined at
zero range. ``atan2(0, 0) = 0`` is returned in those cases; Jacobians are
regularised with a small epsilon.

All functions are vectorised: positions may be shaped ``(3,)`` or
``(..., 3)``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

_EPS = 1e-9


def wrap_angle_deg(angle_deg: ArrayLike) -> FloatArray:
    """Wrap angle(s) to [0, 360) degrees."""
    return np.mod(np.asarray(angle_deg, dtype=float), 360.0)


def wrap_angle_rad_pi(angle_rad: ArrayLike) -> FloatArray:
    """Wrap angle(s) to [-pi, pi) radians (useful for angle residuals)."""
    a = np.asarray(angle_rad, dtype=float)
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def enu_to_spherical(relative_position: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Convert a radar-relative ENU vector to (range, azimuth, elevation).

    Args:
        relative_position: Target minus radar position, shape ``(..., 3)`` [m].

    Returns:
        Tuple ``(range_m, azimuth_deg, elevation_deg)``, each shaped ``(...)``.
    """
    p = np.asarray(relative_position, dtype=float)
    dx, dy, dz = p[..., 0], p[..., 1], p[..., 2]
    horizontal = np.hypot(dx, dy)
    rng = np.sqrt(horizontal**2 + dz**2)
    az = wrap_angle_deg(np.degrees(np.arctan2(dx, dy)))
    el = np.degrees(np.arctan2(dz, horizontal))
    return rng, az, el


def spherical_to_enu(range_m: ArrayLike, azimuth_deg: ArrayLike, elevation_deg: ArrayLike) -> FloatArray:
    """Convert (range, azimuth, elevation) to a radar-relative ENU vector.

    Args:
        range_m: Slant range [m].
        azimuth_deg: Azimuth, clockwise from North [deg].
        elevation_deg: Elevation above horizon [deg].

    Returns:
        Relative ENU position, shape ``(..., 3)`` [m].
    """
    r = np.asarray(range_m, dtype=float)
    az = np.radians(np.asarray(azimuth_deg, dtype=float))
    el = np.radians(np.asarray(elevation_deg, dtype=float))
    cos_el = np.cos(el)
    return np.stack(
        [r * cos_el * np.sin(az), r * cos_el * np.cos(az), r * np.sin(el)],
        axis=-1,
    )


def radial_velocity(relative_position: ArrayLike, relative_velocity: ArrayLike) -> FloatArray:
    """Range rate (Doppler) seen by a stationary radar.

    Args:
        relative_position: Target minus radar position, ``(..., 3)`` [m].
        relative_velocity: Target minus radar velocity, ``(..., 3)`` [m/s].

    Returns:
        Radial velocity [m/s], positive when receding. Zero at zero range.
    """
    p = np.asarray(relative_position, dtype=float)
    v = np.asarray(relative_velocity, dtype=float)
    rng = np.linalg.norm(p, axis=-1)
    dot = np.sum(p * v, axis=-1)
    return np.where(rng > _EPS, dot / np.maximum(rng, _EPS), 0.0)


def cartesian_to_radar(
    target_position: ArrayLike,
    target_velocity: ArrayLike,
    radar_position: ArrayLike,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Full radar measurement of a target from its ENU state.

    Args:
        target_position: Absolute target position(s), ``(..., 3)`` [m].
        target_velocity: Target velocity(ies), ``(..., 3)`` [m/s].
        radar_position: Radar position, ``(3,)`` [m]. Radar assumed static.

    Returns:
        ``(range_m, azimuth_deg, elevation_deg, radial_velocity_mps)``.
    """
    rel = np.asarray(target_position, dtype=float) - np.asarray(radar_position, dtype=float)
    rng, az, el = enu_to_spherical(rel)
    rdot = radial_velocity(rel, target_velocity)
    return rng, az, el, rdot


def radar_to_cartesian(
    range_m: ArrayLike,
    azimuth_deg: ArrayLike,
    elevation_deg: ArrayLike,
    radar_position: ArrayLike,
) -> FloatArray:
    """Absolute ENU position from a radar (range, azimuth, elevation) measurement."""
    return spherical_to_enu(range_m, azimuth_deg, elevation_deg) + np.asarray(radar_position, dtype=float)


def spherical_to_enu_jacobian(range_m: float, azimuth_rad: float, elevation_rad: float) -> FloatArray:
    """Jacobian d(x, y, z) / d(r, az, el) with angles in **radians**.

    Used to propagate spherical measurement covariance into Cartesian
    space: ``R_xyz ≈ J diag(σr², σaz², σel²) Jᵀ`` (first-order).
    """
    r, az, el = float(range_m), float(azimuth_rad), float(elevation_rad)
    sa, ca = np.sin(az), np.cos(az)
    se, ce = np.sin(el), np.cos(el)
    return np.array(
        [
            [ce * sa, r * ce * ca, -r * se * sa],
            [ce * ca, -r * ce * sa, -r * se * ca],
            [se, 0.0, r * ce],
        ]
    )


def radar_measurement_function(state: ArrayLike, radar_position: ArrayLike) -> FloatArray:
    """Nonlinear measurement model h(x) for a CV state, angles in **radians**.

    Args:
        state: ``[x, y, z, vx, vy, vz]`` in ENU.
        radar_position: Radar position ``(3,)``.

    Returns:
        ``[range, azimuth_rad, elevation_rad, radial_velocity]``. Azimuth is in
        [0, 2π) with the clockwise-from-North convention.
    """
    x = np.asarray(state, dtype=float)
    rng, az, el, rdot = cartesian_to_radar(x[:3], x[3:6], radar_position)
    return np.array([rng, np.radians(az), np.radians(el), rdot], dtype=float)


def radar_measurement_jacobian(state: ArrayLike, radar_position: ArrayLike) -> FloatArray:
    """Jacobian of :func:`radar_measurement_function` w.r.t. the 6-D state.

    Returns:
        Array ``(4, 6)``: rows (r, az, el, r_dot), columns (x, y, z, vx, vy, vz).
    """
    x = np.asarray(state, dtype=float)
    p = x[:3] - np.asarray(radar_position, dtype=float)
    v = x[3:6]
    dx, dy, dz = p
    rho2 = max(dx * dx + dy * dy, _EPS)
    rho = np.sqrt(rho2)
    r2 = max(rho2 + dz * dz, _EPS)
    r = np.sqrt(r2)
    rdot = float(p @ v) / r

    H = np.zeros((4, 6))
    H[0, :3] = p / r
    H[1, :3] = [dy / rho2, -dx / rho2, 0.0]
    H[2, :3] = [-dx * dz / (r2 * rho), -dy * dz / (r2 * rho), rho / r2]
    H[3, :3] = (v - rdot * p / r) / r
    H[3, 3:] = p / r
    return H
