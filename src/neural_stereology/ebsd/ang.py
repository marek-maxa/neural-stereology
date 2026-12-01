"""Read EDAX/TSL ``.ang`` files into square-grid orientation maps.

The data block is a whitespace table whose columns are named in the
``# COLUMN_HEADERS`` header line (older files without it get the standard TSL
names).  Euler angles are Bunge, in radians, sample-to-crystal; ``x`` and ``y``
are in microns with ``y`` pointing down the scan.

Hexagonal grids have rows ``YSTEP = XSTEP * sqrt(3) / 2`` apart with every other
row shifted by ``XSTEP / 2``.  Each square-grid pixel takes the value of the
nearest measured point (nearest-neighbor resampling, as in OIM's hex-to-square
conversion), so no orientations are averaged or invented.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .grid import nearest_square_grid

DEFAULT_COLUMNS = ["phi1", "PHI", "phi2", "x", "y", "IQ", "CI", "Phase index", "SEM", "Fit"]


@dataclass(frozen=True)
class EbsdMap:
    """An EBSD map on a square grid.

    ``euler`` has shape ``(H, W, 3)`` (Bunge, radians); row 0 is the smallest
    ``y`` (top of the scan), column 0 the smallest ``x``.  ``properties`` holds
    the remaining per-pixel columns by their header names (``"IQ"``, ``"CI"``,
    ``"Phase index"``, ...).
    """

    euler: np.ndarray
    step: float
    properties: dict[str, np.ndarray] = field(default_factory=dict)
    header: dict[str, str] = field(default_factory=dict)
    source: Path | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.euler.shape[:2]


def _read_header(path: Path) -> tuple[dict[str, str], list[str], int]:
    """Return scalar header entries, column names and the number of header lines."""
    header: dict[str, str] = {}
    columns: list[str] = []
    line_count = 0
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            if not line.startswith("#"):
                break
            line_count += 1
            content = line[1:].strip()
            if content.startswith("COLUMN_HEADERS:"):
                columns = [name.strip() for name in content.split(":", 1)[1].split(",")]
                continue
            key, _, value = content.replace(":", " ", 1).partition(" ")
            if key and key not in header:  # keep the first value (e.g. of the first phase)
                header[key] = value.strip()
    return header, columns, line_count


def read_ang(path: str | Path, *, step: float | None = None) -> EbsdMap:
    """Read an ``.ang`` file and resample it onto a square grid.

    ``step`` defaults to the file's ``XSTEP``.  The grid covers the scan's
    bounding box.
    """
    source = Path(path)
    header, columns, header_lines = _read_header(source)
    table = pd.read_csv(
        source, sep=r"\s+", skiprows=header_lines, header=None, engine="c"
    ).to_numpy(dtype=float)
    if not columns:
        extra = [f"column_{index}" for index in range(len(DEFAULT_COLUMNS), table.shape[1])]
        columns = (DEFAULT_COLUMNS + extra)[: table.shape[1]]
    if len(columns) != table.shape[1]:
        raise ValueError(
            f"{source.name}: {table.shape[1]} data columns but {len(columns)} column names."
        )

    step = float(step if step is not None else header.get("XSTEP", "nan"))
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Grid step must be a positive number (XSTEP missing?).")

    nearest = nearest_square_grid(table[:, 3], table[:, 4], step)

    return EbsdMap(
        euler=table[:, :3].astype(np.float32)[nearest],
        step=step,
        properties={name: table[nearest, index] for index, name in enumerate(columns) if index >= 5},
        header=header,
        source=source,
    )
