"""Inverse pole figure (IPF) coloring of orientation maps.

For an orientation ``g`` (Bunge, sample-to-crystal) and a sample direction ``r``,
the IPF color is the color of the crystal direction ``g r`` reduced to the
standard stereographic triangle of the cubic Laue group m-3m, using the TSL color
key ([001] red, [101] green, [111] blue) as implemented in orix.
"""

from __future__ import annotations

import numpy as np
from orix.plot import IPFColorKeyTSL
from orix.quaternion import Orientation, symmetry
from orix.vector import Vector3d

CUBIC = symmetry.Oh


def ipf_rgb(
    euler: np.ndarray,
    direction: tuple[float, float, float] | np.ndarray = (0.0, 1.0, 0.0),
    *,
    missing_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Return IPF colors in ``[0, 1]`` for Euler angles of shape ``(..., 3)``.

    ``direction`` is the sample reference direction (normalization not required).
    Pixels whose Euler angles contain NaN get ``missing_color``.
    """
    euler = np.asarray(euler, dtype=float)
    if euler.shape[-1] != 3:
        raise ValueError("Euler angles must have a trailing dimension of size 3.")
    direction = np.asarray(direction, dtype=float)
    if direction.shape != (3,) or not np.linalg.norm(direction) > 0:
        raise ValueError("direction must be a non-zero 3-vector.")

    flat = euler.reshape(-1, 3)
    valid = np.all(np.isfinite(flat), axis=1)
    colors = np.empty((flat.shape[0], 3), dtype=float)
    colors[~valid] = missing_color
    if valid.any():
        orientations = Orientation.from_euler(flat[valid], symmetry=CUBIC)
        key = IPFColorKeyTSL(CUBIC, direction=Vector3d(direction))
        colors[valid] = key.orientation2color(orientations)
    return colors.reshape(euler.shape)
