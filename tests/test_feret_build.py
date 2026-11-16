"""Regression test: Feret tools built from source match the committed binaries.

Skipped when no C++ compiler, make or voro++ installation is available.
"""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

CPP_DIR = Path(__file__).resolve().parents[1] / "src" / "lamella" / "cpp"
VORO_PREFIX = Path(os.environ.get("VORO_PREFIX", "/usr/local"))
OUTPUTS = {"Feret": ("feret", "volume_function"), "Feret_tiny": ("feret_small",)}

have_toolchain = shutil.which("make") and shutil.which(os.environ.get("CXX", "g++"))
have_voro = any(
    (VORO_PREFIX / "include" / sub / "voro++.hh").is_file() for sub in ("", "voro++")
)
pytestmark = pytest.mark.skipif(
    not (have_toolchain and have_voro), reason="C++ toolchain or voro++ not available"
)


def _write_inputs(directory: Path) -> None:
    """Small random Laguerre configuration in the unit cube with random twin normals."""
    rng = np.random.default_rng(7)
    count = 40
    points = rng.uniform(0.05, 0.95, size=(count, 3))
    radii = rng.uniform(0.05, 0.15, size=count)
    normals = rng.normal(size=(count, 3))
    data = directory / "data"
    data.mkdir()
    with open(data / "tessellation", "w") as file:
        for index, (point, radius) in enumerate(zip(points, radii), start=1):
            file.write(f"{index} {point[0]} {point[1]} {point[2]} {radius}\n")
    with open(data / "normals", "w") as file:
        for index, normal in enumerate(normals, start=1):
            file.write(f"{index} {normal[0]} {normal[1]} {normal[2]}\n")


def _run(binary: Path, workdir: Path) -> None:
    subprocess.run(
        [str(binary), "./data/tessellation", "./data/normals"],
        cwd=workdir,
        check=True,
        capture_output=True,
    )


def test_source_build_reproduces_committed_binaries(tmp_path):
    build = tmp_path / "build"
    subprocess.run(
        ["make", "-C", str(CPP_DIR), f"OUT={build}", f"VORO_PREFIX={VORO_PREFIX}"],
        check=True,
        capture_output=True,
    )

    for name, outputs in OUTPUTS.items():
        committed_dir, rebuilt_dir = tmp_path / f"{name}_committed", tmp_path / f"{name}_rebuilt"
        for workdir, binary in ((committed_dir, CPP_DIR / name), (rebuilt_dir, build / name)):
            workdir.mkdir()
            _write_inputs(workdir)
            _run(binary, workdir)

        for output in outputs:
            committed = np.loadtxt(committed_dir / "data" / output)
            rebuilt = np.loadtxt(rebuilt_dir / "data" / output)
            assert committed.shape == rebuilt.shape
            assert committed.shape[0] == 40
            np.testing.assert_array_equal(committed, rebuilt)
