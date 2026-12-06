"""Consistency of a lamellar ``2scale.tess`` with the specification given to Neper.

The lamella generator describes every parent cell to Neper by a list of segment
widths (``lam_wid``) and one orientation per segment (``cell<i>``).  Neper is
free to build a different number of lamellae than specified (it repeats the
widths if they end before the cell does and skips a last lamella it considers
too thin), and it then assigns the orientations by position, so a single extra
or missing subcell leaves a subcell with a wrong or default orientation.  Such
a tessellation is not a realization of the model and must not enter a dataset.

The check compares, for every parent cell, the subcells of the tessellation
with the specification: their number and their orientations in order.  It does
not measure widths or volumes; with the correct number of lamellae these follow
from the specification, since Neper places the lamellae at the given widths
from one end of the cell.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neural_stereology.sections import Tessellation, read_tessellation

# Neper writes orientations with 12 decimals and does not transform them.
ORIENTATION_TOLERANCE = 1e-9


@dataclass(frozen=True)
class LamellaCheck:
    """Differences between a lamellar tessellation and its specification.

    Attributes:
        subcell_count: Number of cells in the tessellation.
        specified_segment_count: Number of segments in the specification.
        count_mismatches: ``parent id -> (subcells found, segments specified)``
            for parents where the two differ; a parent without any subcell has
            0 found, a parent unknown to the specification has 0 specified.
        orientation_mismatches: Parents with the specified number of subcells
            whose orientations differ from the specified sequence.
    """

    subcell_count: int
    specified_segment_count: int
    count_mismatches: dict[int, tuple[int, int]]
    orientation_mismatches: tuple[int, ...]

    @property
    def is_consistent(self) -> bool:
        return not self.count_mismatches and not self.orientation_mismatches

    def summary(self) -> str:
        if self.is_consistent:
            return f"consistent: {self.subcell_count} subcells as specified"
        return (
            f"inconsistent: {self.subcell_count} subcells for "
            f"{self.specified_segment_count} specified segments; "
            f"subcell count differs in parents {sorted(self.count_mismatches)}, "
            f"orientations differ in parents {list(self.orientation_mismatches)}"
        )


def read_lamella_specification(data_dir: str | Path) -> dict[int, np.ndarray]:
    """Specified segment orientations of every parent cell, shape ``(segments, 3)``.

    Reads ``lam_wid`` (``<id> w1:w2:...``; a zero width is the padding of
    single-segment cells and is not a segment) and the matching ``cell<id>``
    files, and requires that both give the same number of segments.
    """
    data_dir = Path(data_dir)
    specification: dict[int, np.ndarray] = {}
    for line in (data_dir / "lam_wid").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        identifier, widths_text = line.split(maxsplit=1)
        widths = [float(value) for value in widths_text.strip().split(":")]
        segment_count = sum(width > 0 for width in widths)
        orientations = np.loadtxt(data_dir / f"cell{identifier}", ndmin=2)
        if len(orientations) != segment_count:
            raise ValueError(
                f"Specification of cell {identifier} is inconsistent: "
                f"{segment_count} widths, {len(orientations)} orientations."
            )
        specification[int(identifier)] = orientations
    return specification


def compare_with_specification(
    tessellation: Tessellation, specification: dict[int, np.ndarray]
) -> LamellaCheck:
    """Compare the subcells of ``tessellation`` with the specified segments."""
    # Neper numbers the subcells of a parent consecutively, in the order of the
    # lamellae along the lamella normal, so sorting by id restores that order.
    subcells: dict[int, list[int]] = defaultdict(list)
    for cell_id in sorted(tessellation.cell_ids):
        subcells[tessellation.parent_cell_ids[cell_id]].append(cell_id)

    count_mismatches: dict[int, tuple[int, int]] = {}
    orientation_mismatches: list[int] = []
    for parent in sorted(set(subcells) | set(specification)):
        found = subcells.get(parent, [])
        specified = specification.get(parent, np.empty((0, 3)))
        if len(found) != len(specified):
            count_mismatches[parent] = (len(found), len(specified))
            continue
        orientations = [tessellation.orientations.get(cell_id) for cell_id in found]
        if any(orientation is None for orientation in orientations) or not np.allclose(
            np.asarray(orientations, dtype=float),
            specified,
            rtol=0.0,
            atol=ORIENTATION_TOLERANCE,
        ):
            orientation_mismatches.append(parent)

    return LamellaCheck(
        subcell_count=len(tessellation.cell_ids),
        specified_segment_count=sum(len(rows) for rows in specification.values()),
        count_mismatches=count_mismatches,
        orientation_mismatches=tuple(orientation_mismatches),
    )


def check_lamellar_tessellation(
    tess_path: str | Path, data_dir: str | Path
) -> LamellaCheck:
    """Check ``2scale.tess`` against ``lam_wid`` and ``cell<i>`` in ``data_dir``."""
    return compare_with_specification(
        read_tessellation(tess_path), read_lamella_specification(data_dir)
    )
