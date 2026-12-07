"""Generation of datasets of virtual sections with known model parameters.

Implemented structure type ``"laguerre"`` (dataset v0): the Laguerre tessellation is
fixed and has no lamellae; a sample is a new realization of the cell orientations with
its own texture parameter kappa.  The section geometry is therefore computed once and
shared by all samples, and a sample only stores its orientation table.

Every random quantity of sample ``i`` is drawn from a stream seeded by
``[config.seed, i, purpose]``.  A sample therefore depends on nothing but the config
and its index: datasets can be resumed, extended by raising ``n_samples`` and
regenerated sample by sample.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm

from ..inputs import sample_orientations
from ..sections import Tessellation, compute_section, read_tessellation
from ..utils import StageTimer
from .store import SPLITS, DatasetStore, SectionGeometry

logger = logging.getLogger(__name__)

STRUCTURES = ("laguerre",)
# Purposes of the per-sample random streams (third element of the seed).
_STREAM_DESIGN, _STREAM_ORIENTATIONS = 0, 1
# Generator coordinates are written with 8 decimals in `tessellation` and 12 in `.tess`.
_GENERATOR_TOLERANCE = 1e-7


@dataclass(frozen=True)
class SectionConfig:
    """Sections cut from every structure: ``n_positions`` planes per normal axis, equally
    spaced in ``[margin, 1 - margin]`` (relative to the domain), ``resolution`` pixels per side."""

    axes: tuple[str, ...] = ("x", "y")
    n_positions: int = 11
    margin: float = 0.05
    resolution: int = 256

    def planes(self) -> list[tuple[str, float]]:
        positions = np.linspace(self.margin, 1.0 - self.margin, self.n_positions)
        return [(axis, float(position)) for axis in self.axes for position in positions]


@dataclass(frozen=True)
class DatasetConfig:
    """Design of a dataset.

    ``tessellation`` is the generator's input file (rows ``id x y z r``); it fixes the number
    and order of cells in the orientation table.  ``geometry_tess`` is the Neper tessellation
    of the observation window that is sectioned.  ``split`` gives the probabilities with which
    a structure is assigned to train / validation / test.
    """

    name: str
    seed: int
    n_samples: int
    kappa_range: tuple[float, float]
    tessellation: str
    geometry_tess: str
    structure: str = "laguerre"
    sections: SectionConfig = field(default_factory=SectionConfig)
    split: dict[str, float] = field(default_factory=lambda: {"train": 0.8, "validation": 0.1, "test": 0.1})

    def __post_init__(self) -> None:
        if self.structure not in STRUCTURES:
            raise ValueError(f"structure must be one of {STRUCTURES}.")
        low, high = self.kappa_range
        if not 0.0 <= low <= high:
            raise ValueError("kappa_range must satisfy 0 <= low <= high.")
        if tuple(self.split) != SPLITS or abs(sum(self.split.values()) - 1.0) > 1e-9:
            raise ValueError(f"split must give probabilities of {SPLITS} summing to 1.")
        if self.n_samples < 0:
            raise ValueError("n_samples must be non-negative.")

    @classmethod
    def from_dict(cls, values: dict) -> DatasetConfig:
        values = dict(values)
        sections = dict(values.pop("sections", {}))
        if "axes" in sections:
            sections["axes"] = tuple(sections["axes"])
        sections = SectionConfig(**sections)
        values["kappa_range"] = tuple(values["kappa_range"])
        return cls(sections=sections, **values)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))


def load_dataset_config(path: str | Path) -> DatasetConfig:
    return DatasetConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------- geometry


def read_generators(path: str | Path) -> np.ndarray:
    """Generator coordinates ``(cells, 3)`` from the generator's ``tessellation`` input."""
    table = np.loadtxt(path, ndmin=2)
    if table.shape[1] < 4:
        raise ValueError("tessellation rows must be 'id x y z r'.")
    return table[:, 1:4]


def match_cells_to_generators(tessellation: Tessellation, generators: np.ndarray) -> dict[int, int]:
    """Map every cell id of a Neper tessellation to the row of its generator.

    The window tessellation numbers only the cells that hit the window, while orientations
    are stored in the order of all generators.  Both files carry the generator coordinates,
    which identifies the cells without relying on any particular run of the 3D generator.
    """
    if not tessellation.seeds:
        raise ValueError("The Neper tessellation has no *seed section to identify its cells.")
    cell_ids = sorted(tessellation.seeds)
    coordinates = np.array([tessellation.seeds[cell_id][:3] for cell_id in cell_ids])
    distances, rows = cKDTree(generators).query(coordinates)
    if distances.max() > _GENERATOR_TOLERANCE:
        worst = cell_ids[int(distances.argmax())]
        raise ValueError(f"Cell {worst} has no generator within {_GENERATOR_TOLERANCE} (distance {distances.max():.2e}).")
    if len(set(rows.tolist())) != len(rows):
        raise ValueError("Two cells were matched to the same generator.")
    return dict(zip(cell_ids, rows.tolist()))


def build_section_geometry(
    tessellation: Tessellation, cell_rows: dict[int, int], sections: SectionConfig
) -> SectionGeometry:
    """Cut and rasterize all configured sections; pixels hold orientation-table rows."""
    lookup = np.full(max(cell_rows) + 1, -1, dtype=np.int32)
    lookup[list(cell_rows)] = list(cell_rows.values())
    planes = sections.planes()
    maps = []
    for axis, position in planes:
        section = compute_section(tessellation, axis=axis, position=position, resolution=sections.resolution)
        rows = lookup[section.cell_ids]
        if rows.min() < 0:
            raise ValueError(f"Section {axis} = {position} contains a cell without a generator row.")
        maps.append(rows)
    cell_index = np.stack(maps)
    dtype = np.int16 if cell_index.max() < np.iinfo(np.int16).max else np.int32
    return SectionGeometry(
        cell_index=cell_index.astype(dtype),
        axes=tuple(axis for axis, _ in planes),
        positions=np.array([position for _, position in planes]),
    )


# ------------------------------------------------------------------------------ design


def sample_design(config: DatasetConfig, index: int) -> tuple[float, str, list[int]]:
    """Return ``(kappa, split, orientation_seed)`` of sample ``index``."""
    rng = np.random.default_rng([config.seed, index, _STREAM_DESIGN])
    kappa = float(rng.uniform(*config.kappa_range))
    split = SPLITS[int(np.searchsorted(np.cumsum(list(config.split.values())), rng.uniform(), side="right").clip(max=2))]
    return kappa, split, [config.seed, index, _STREAM_ORIENTATIONS]


# -------------------------------------------------------------------------- generation


def generate_dataset(config: DatasetConfig, root: str | Path, *, progress: bool = True) -> StageTimer:
    """Generate (or resume, or extend) the dataset in ``root``; returns the stage timings."""
    timer = StageTimer()
    store = DatasetStore(root)
    _check_compatible(store, config)

    with timer.stage("geometry"):
        generators = read_generators(config.tessellation)
        if (store.geometry_dir / "sections.npz").is_file():
            geometry = store.read_shared_geometry()
        else:
            tessellation = read_tessellation(config.geometry_tess)
            cell_rows = match_cells_to_generators(tessellation, generators)
            geometry = build_section_geometry(tessellation, cell_rows, config.sections)
            store.write_shared_geometry(geometry)
            shutil.copyfile(config.geometry_tess, store.geometry_dir / Path(config.geometry_tess).name)
            shutil.copyfile(config.tessellation, store.geometry_dir / "tessellation")
        logger.info("Geometry: %d sections, %d cells in sections.", len(geometry), len(np.unique(geometry.cell_index)))

    store.write_metadata(config.to_dict(), _provenance(config))

    missing = [index for index in range(config.n_samples) if not store.has_sample(index)]
    logger.info("Samples: %d requested, %d to generate.", config.n_samples, len(missing))
    for index in tqdm(missing, desc="samples", disable=not progress):
        kappa, split, orientation_seed = sample_design(config, index)
        with timer.stage("orientations"):
            orientations = sample_orientations(len(generators), kappa, seed=orientation_seed)
        with timer.stage("write"):
            store.write_sample(index, orientations, parameters={"kappa": kappa}, seed=orientation_seed, split=split)

    with timer.stage("manifest"):
        manifest = store.write_manifest()
    logger.info("Split sizes: %s", manifest["split"].value_counts().to_dict() if len(manifest) else {})
    logger.info("Timing:\n%s", timer.summary())
    return timer


def _check_compatible(store: DatasetStore, config: DatasetConfig) -> None:
    """Refuse to mix samples of different designs in one directory (``n_samples`` may change)."""
    if not store.metadata_path.is_file():
        return
    existing = {**store.read_metadata()["config"], "n_samples": None}
    requested = {**config.to_dict(), "n_samples": None}
    if existing != requested:
        raise ValueError(f"{store.root} holds a dataset with a different config; use a new directory.")


def _provenance(config: DatasetConfig) -> dict:
    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "versions": {name: version(name) for name in ("neural-stereology", "numpy", "orix")},
        "sha256": {
            "tessellation": _sha256(config.tessellation),
            "geometry_tess": _sha256(config.geometry_tess),
        },
    }


def _git(*arguments: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *arguments], cwd=Path(__file__).parent, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
