"""On-disk layout of a dataset: one directory per sample plus a manifest.

    <root>/
        dataset.json          config and provenance of the dataset
        manifest.csv          one row per sample (index, split, parameters, seed)
        geometry/sections.npz section geometry shared by all samples (if any)
        samples/000123/
            sample.json       parameters, seed and split of the sample
            orientation       Bunge Euler angles (radians), one row per cell
            sections.npz      section geometry of this sample (if not shared)

A sample is a 3D structure; all its sections belong to one split, so sections of one
structure can never end up on both sides of a train/test boundary.

The sample directories are the source of truth: each is written to a temporary
directory and renamed, so an interrupted run leaves no half-written sample, and
``manifest.csv`` can always be rebuilt from them.  Nothing outside this module
should depend on the layout; a sample is read as a :class:`Sample`, which looks the
same whether its section geometry is shared (fixed tessellation, only orientations
vary) or its own (every sample a new 3D structure).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FORMAT_VERSION = 1
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class SectionGeometry:
    """Rasterized sections of one 3D structure, as indices into its orientation table.

    ``cell_index[s, i, j]`` is the row of the orientation table that holds the
    orientation under pixel ``(i, j)`` of section ``s`` (raster origin top-left, the
    third model axis pointing up for sections normal to x or y).  ``axes[s]`` is the
    normal of the section plane and ``positions[s]`` its relative position in the domain.
    """

    cell_index: np.ndarray
    axes: tuple[str, ...]
    positions: np.ndarray

    def __post_init__(self) -> None:
        if self.cell_index.ndim != 3:
            raise ValueError("cell_index must have shape (sections, height, width).")
        if not len(self.axes) == len(self.positions) == len(self.cell_index):
            raise ValueError("One axis and one position per section are required.")

    def __len__(self) -> int:
        return len(self.cell_index)

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path, cell_index=self.cell_index, axes=np.array(self.axes), positions=self.positions
        )

    @classmethod
    def load(cls, path: Path) -> SectionGeometry:
        with np.load(path) as data:
            return cls(data["cell_index"], tuple(str(axis) for axis in data["axes"]), data["positions"])


@dataclass(frozen=True)
class Sample:
    """One 3D structure: its model parameters, cell orientations and sections."""

    index: int
    parameters: dict[str, float]
    seed: list[int]
    split: str
    orientations: np.ndarray
    geometry: SectionGeometry

    def euler_maps(self) -> np.ndarray:
        """Orientation maps of all sections, shape ``(sections, height, width, 3)``, float32.

        Same representation as ``Section.orientations`` and ``EbsdMap.euler``; any input
        channels of a network (IPF colors, ...) are computed from it.
        """
        return self.orientations[self.geometry.cell_index].astype(np.float32)


class DatasetStore:
    """Reads and writes one dataset directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._shared_geometry: SectionGeometry | None = None

    # ------------------------------------------------------------------ dataset level

    @property
    def metadata_path(self) -> Path:
        return self.root / "dataset.json"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.csv"

    @property
    def geometry_dir(self) -> Path:
        return self.root / "geometry"

    def write_metadata(self, config: dict, provenance: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        content = {"format_version": FORMAT_VERSION, "config": config, "provenance": provenance}
        self.metadata_path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")

    def read_metadata(self) -> dict:
        content = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if content.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Unsupported dataset format version: {content.get('format_version')}.")
        return content

    def write_shared_geometry(self, geometry: SectionGeometry) -> None:
        self.geometry_dir.mkdir(parents=True, exist_ok=True)
        geometry.save(self.geometry_dir / "sections.npz")
        self._shared_geometry = geometry

    def read_shared_geometry(self) -> SectionGeometry:
        if self._shared_geometry is None:
            self._shared_geometry = SectionGeometry.load(self.geometry_dir / "sections.npz")
        return self._shared_geometry

    # ------------------------------------------------------------------- sample level

    def sample_dir(self, index: int) -> Path:
        return self.root / "samples" / f"{index:06d}"

    def has_sample(self, index: int) -> bool:
        return (self.sample_dir(index) / "sample.json").is_file()

    def sample_indices(self) -> list[int]:
        samples = self.root / "samples"
        if not samples.is_dir():
            return []
        return sorted(int(path.name) for path in samples.iterdir() if path.name.isdigit() and self.has_sample(int(path.name)))

    def write_sample(
        self,
        index: int,
        orientations: np.ndarray,
        *,
        parameters: dict[str, float],
        seed: list[int],
        split: str,
        geometry: SectionGeometry | None = None,
    ) -> None:
        """Write one sample atomically.  ``geometry=None`` means the shared geometry applies."""
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}.")
        orientations = np.asarray(orientations, dtype=float)
        if orientations.ndim != 2 or orientations.shape[1] != 3:
            raise ValueError("orientations must have shape (cells, 3).")

        final = self.sample_dir(index)
        temporary = final.with_name(final.name + ".tmp")
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        # 17 significant digits round-trip float64 exactly; same format as the generator's input.
        np.savetxt(temporary / "orientation", orientations, fmt="%.17g")
        if geometry is not None:
            geometry.save(temporary / "sections.npz")
        record = {"index": index, "split": split, "parameters": parameters, "seed": list(seed)}
        (temporary / "sample.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if final.exists():
            shutil.rmtree(final)
        temporary.rename(final)

    def read_sample(self, index: int) -> Sample:
        directory = self.sample_dir(index)
        record = json.loads((directory / "sample.json").read_text(encoding="utf-8"))
        own_geometry = directory / "sections.npz"
        geometry = SectionGeometry.load(own_geometry) if own_geometry.is_file() else self.read_shared_geometry()
        return Sample(
            index=record["index"],
            parameters=record["parameters"],
            seed=record["seed"],
            split=record["split"],
            orientations=np.loadtxt(directory / "orientation", ndmin=2),
            geometry=geometry,
        )

    # ----------------------------------------------------------------------- manifest

    def write_manifest(self) -> pd.DataFrame:
        """Rebuild ``manifest.csv`` from the sample directories and return it."""
        rows = []
        for index in self.sample_indices():
            record = json.loads((self.sample_dir(index) / "sample.json").read_text(encoding="utf-8"))
            rows.append(
                {"index": index, "split": record["split"], **record["parameters"], "seed": json.dumps(record["seed"])}
            )
        manifest = pd.DataFrame(rows)
        manifest.to_csv(self.manifest_path, index=False)
        return manifest

    def read_manifest(self) -> pd.DataFrame:
        return pd.read_csv(self.manifest_path)
