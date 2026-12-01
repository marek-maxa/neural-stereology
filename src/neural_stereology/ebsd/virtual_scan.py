"""Virtual EBSD scans of synthetic sections.

A synthetic section is "measured" the way the real map was: orientations are
sampled at the points of a hexagonal grid with spacing ``step`` and the result
is resampled onto a square grid by the same nearest-neighbor step that
:func:`~neural_stereology.ebsd.ang.read_ang` applies to real scans.  Boundaries
are therefore pixelated identically in synthetic and real maps.

Optional orientation noise perturbs every measured point by an independent
rotation with rotation vector ``omega ~ N(0, sigma^2 I)``.  The misorientation of
two neighbors is then about ``|omega_1 - omega_2|`` with median ``~2.18 sigma``;
``sigma = 0.2 deg`` reproduces the median neighbor misorientation (0.43 deg)
measured inside grains of the real map.  The real map's noise is spatially
correlated (NPAR averaging) and partly smooth lattice curvature, which this
model does not capture.
"""

from __future__ import annotations

import numpy as np
from orix.quaternion import Orientation

from ..sections import Section
from ..sections.generator import label_points
from .ang import EbsdMap
from .grid import hex_grid, nearest_square_grid


def _random_rotation_matrices(
    count: int, sigma_rad: float, rng: np.random.Generator
) -> np.ndarray:
    """Rotation matrices exp([omega]_x) for omega ~ N(0, sigma^2 I) (Rodrigues formula)."""
    omega = rng.normal(scale=sigma_rad, size=(count, 3))
    angle = np.linalg.norm(omega, axis=1)
    axis = omega / np.where(angle > 0, angle, 1.0)[:, None]
    kx, ky, kz = axis.T
    zero = np.zeros(count)
    skew = np.stack(
        [np.stack([zero, -kz, ky], 1), np.stack([kz, zero, -kx], 1), np.stack([-ky, kx, zero], 1)],
        axis=1,
    )
    sine, cosine = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + sine * skew + (1.0 - cosine) * (skew @ skew)


def perturb_orientations(
    euler: np.ndarray, sigma_deg: float, rng: np.random.Generator
) -> np.ndarray:
    """Apply independent isotropic orientation noise to Euler angles ``(N, 3)``."""
    euler = np.asarray(euler, dtype=float)
    if sigma_deg <= 0:
        return euler.copy()
    result = np.full_like(euler, np.nan)
    valid = np.all(np.isfinite(euler), axis=1)
    matrices = Orientation.from_euler(euler[valid]).to_matrix()
    noise = _random_rotation_matrices(int(valid.sum()), np.radians(sigma_deg), rng)
    result[valid] = Orientation.from_matrix(noise @ matrices).to_euler()
    return result


def virtual_scan(
    section: Section,
    step: float,
    *,
    orientation_noise_deg: float = 0.0,
    seed: int | None = None,
) -> EbsdMap:
    """Measure ``section`` on a hexagonal grid and resample it to a square grid.

    ``step`` is in the section's length units (the model's unit cube).  The
    returned map has row 0 at the top of the section window (largest ``v``),
    like a real scan with ``y`` pointing down, and carries ``"cell_id"`` and
    ``"parent_cell_id"`` as properties.
    """
    if step <= 0:
        raise ValueError("step must be positive.")
    umin, umax, vmin, vmax = section.window
    points = hex_grid(umax - umin, vmax - vmin, step)
    uv = np.column_stack((umin + points[:, 0], vmax - points[:, 1]))
    # Points on the domain boundary would be on polygon edges; nudge them inside.
    margin = 1e-9 * max(umax - umin, vmax - vmin)
    uv = np.clip(uv, [umin + margin, vmin + margin], [umax - margin, vmax - margin])
    cell_ids, parent_ids = label_points(section.polygons, uv)

    orientation_by_cell = {
        polygon.cell_id: polygon.orientation
        for polygon in section.polygons
        if polygon.orientation is not None
    }
    euler = np.full((len(points), 3), np.nan)
    for cell_id, orientation in orientation_by_cell.items():
        euler[cell_ids == cell_id] = orientation
    if orientation_noise_deg > 0:
        euler = perturb_orientations(euler, orientation_noise_deg, np.random.default_rng(seed))

    nearest = nearest_square_grid(points[:, 0], points[:, 1], step)
    return EbsdMap(
        euler=euler.astype(np.float32)[nearest],
        step=step,
        properties={"cell_id": cell_ids[nearest], "parent_cell_id": parent_ids[nearest]},
        header={"GRID": "HexGrid (virtual)", "XSTEP": str(step)},
        source=None,
    )
