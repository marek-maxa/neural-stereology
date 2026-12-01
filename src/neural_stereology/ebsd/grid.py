"""Measurement grids shared by real scans and virtual scans of synthetic sections."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def hex_grid(width: float, height: float, step: float) -> np.ndarray:
    """Points of a TSL ``HexGrid`` covering ``[0, width] x [0, height]``.

    Rows are ``step * sqrt(3) / 2`` apart; odd rows are shifted by ``step / 2``
    (and therefore hold one point fewer), as in EDAX/TSL hexagonal scans.
    Returns ``(N, 2)`` coordinates ``(x, y)`` with ``y`` pointing down.
    """
    if step <= 0 or width < 0 or height < 0:
        raise ValueError("step must be positive and the extent non-negative.")
    row_step = step * np.sqrt(3.0) / 2.0
    slack = 1e-9 * step  # include the far edge despite floating-point round-off
    rows = []
    for index, y in enumerate(np.arange(0.0, height + slack, row_step)):
        offset = step / 2 if index % 2 else 0.0
        x = np.arange(offset, width + slack, step)
        rows.append(np.column_stack((x, np.full_like(x, y))))
    return np.vstack(rows)


def nearest_square_grid(x: np.ndarray, y: np.ndarray, step: float) -> np.ndarray:
    """Index of the nearest measured point for every pixel of a square grid.

    The grid has spacing ``step`` and spans the bounding box of the points;
    row 0 is the smallest ``y``, column 0 the smallest ``x``.  Nearest-neighbor
    assignment copies measured values and never averages orientations.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    grid_x, grid_y = np.meshgrid(
        np.arange(x.min(), x.max() + step / 2, step),
        np.arange(y.min(), y.max() + step / 2, step),
    )
    _, nearest = cKDTree(np.column_stack((x, y))).query(
        np.column_stack((grid_x.ravel(), grid_y.ravel()))
    )
    return nearest.reshape(grid_x.shape)
