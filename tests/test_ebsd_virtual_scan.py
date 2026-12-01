import numpy as np
import pytest
from orix.quaternion import Orientation, symmetry
from tess_helpers import BOX_ORIENTATION, L_ORIENTATION, l_and_box_text

from neural_stereology.ebsd import (
    hex_grid,
    nearest_square_grid,
    perturb_orientations,
    virtual_scan,
)
from neural_stereology.sections import compute_section, read_tessellation


@pytest.fixture
def l_and_box_section(tmp_path):
    path = tmp_path / "l_and_box.tess"
    path.write_text(l_and_box_text())
    return compute_section(read_tessellation(path), axis="z", position=0.5, resolution=8)


def test_hex_grid_matches_tsl_layout():
    points = hex_grid(1.0, 1.0, 0.25)

    rows = np.unique(np.round(points[:, 1], 9))
    np.testing.assert_allclose(np.diff(rows), 0.25 * np.sqrt(3) / 2)
    even = points[np.isclose(points[:, 1], rows[0])][:, 0]
    odd = points[np.isclose(points[:, 1], rows[1])][:, 0]
    np.testing.assert_allclose(even, [0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(odd, [0.125, 0.375, 0.625, 0.875])
    assert points.max(axis=0) == pytest.approx([1.0, rows[-1]])
    assert rows[-1] <= 1.0


def test_nearest_square_grid_copies_closest_point():
    x = np.array([0.0, 1.0, 0.0, 1.0])
    y = np.array([0.0, 0.0, 1.0, 1.0])

    nearest = nearest_square_grid(x, y, 1.0)

    np.testing.assert_array_equal(nearest, [[0, 1], [2, 3]])


def test_virtual_scan_measures_every_pixel_with_cell_orientations(l_and_box_section):
    scan = virtual_scan(l_and_box_section, step=0.02)

    cell_ids = scan.properties["cell_id"]
    assert not np.isnan(scan.euler).any()
    assert set(np.unique(cell_ids)) == {1, 2}
    # The box (cell 2) fills the quarter x > 0.5, y > 0.5, i.e. the top-right of the scan.
    assert np.mean(cell_ids == 2) == pytest.approx(0.25, abs=0.03)
    assert cell_ids[0, -1] == 2 and cell_ids[-1, 0] == 1
    np.testing.assert_allclose(scan.euler[0, -1], BOX_ORIENTATION, rtol=1e-6)
    np.testing.assert_allclose(scan.euler[-1, 0], L_ORIENTATION, rtol=1e-6)


def test_virtual_scan_noise_is_small_and_reproducible(l_and_box_section):
    clean = virtual_scan(l_and_box_section, step=0.05)
    noisy = virtual_scan(l_and_box_section, step=0.05, orientation_noise_deg=0.2, seed=3)
    again = virtual_scan(l_and_box_section, step=0.05, orientation_noise_deg=0.2, seed=3)

    np.testing.assert_array_equal(noisy.euler, again.euler)
    angles = Orientation.from_euler(clean.euler.reshape(-1, 3), symmetry.Oh).angle_with(
        Orientation.from_euler(noisy.euler.reshape(-1, 3), symmetry.Oh), degrees=True
    )
    assert 0 < np.median(angles) < 1.0


def test_perturbation_matches_calibration_and_keeps_missing_values():
    rng = np.random.default_rng(0)
    base = np.tile([[0.3, 0.7, 1.1]], (20000, 1))
    first = perturb_orientations(base, 0.2, rng)
    second = perturb_orientations(base, 0.2, rng)

    misorientation = Orientation.from_euler(first, symmetry.Oh).angle_with(
        Orientation.from_euler(second, symmetry.Oh), degrees=True
    )
    # Two independent N(0, sigma^2 I) rotation vectors: median |difference| ~ 2.18 sigma.
    assert np.median(misorientation) == pytest.approx(2.175 * 0.2, rel=0.03)

    with_missing = base[:3].copy()
    with_missing[1] = np.nan
    result = perturb_orientations(with_missing, 0.2, rng)
    assert np.isnan(result[1]).all() and np.isfinite(result[[0, 2]]).all()
    np.testing.assert_array_equal(perturb_orientations(base[:2], 0.0, rng), base[:2])
