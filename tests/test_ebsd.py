import numpy as np
import pytest
from orix.quaternion import Orientation

from neural_stereology.ebsd import ipf_rgb, read_ang

# orix interpolates the TSL color key on a grid; pure corner colors come out within ~0.01.
COLOR_TOLERANCE = 0.02

def _euler_aligning(crystal_direction, sample_direction=(0.0, 1.0, 0.0)):
    """Bunge Euler angles of an orientation g with g @ sample_direction ∥ crystal_direction."""
    crystal = np.asarray(crystal_direction, float)
    crystal /= np.linalg.norm(crystal)
    sample = np.asarray(sample_direction, float)
    sample /= np.linalg.norm(sample)
    # Rodrigues rotation taking `sample` onto `crystal` (vectors are not antiparallel here).
    axis = np.cross(sample, crystal)
    sine, cosine = np.linalg.norm(axis), float(sample @ crystal)
    if sine < 1e-12:
        matrix = np.eye(3)
    else:
        k = axis / sine
        skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        matrix = np.eye(3) + sine * skew + (1 - cosine) * skew @ skew
    return Orientation.from_matrix(matrix).to_euler()[0]


@pytest.mark.parametrize(
    "crystal_direction,expected",
    [
        ((0, 0, 1), (1, 0, 0)),  # <001> red
        ((1, 0, 1), (0, 1, 0)),  # <101> green
        ((1, 1, 1), (0, 0, 1)),  # <111> blue
        ((0, 1, 0), (1, 0, 0)),  # symmetry-equivalent to <001>
    ],
)
def test_ipf_corners_of_standard_triangle(crystal_direction, expected):
    euler = _euler_aligning(crystal_direction)

    color = ipf_rgb(euler[None, :], direction=(0, 1, 0))[0]

    np.testing.assert_allclose(color, expected, atol=COLOR_TOLERANCE)


def test_ipf_identity_depends_on_reference_direction():
    identity = np.zeros((1, 3))
    # Identity maps sample Y onto crystal [010] (red), sample (1,1,1) onto [111] (blue).
    np.testing.assert_allclose(ipf_rgb(identity, (0, 1, 0))[0], (1, 0, 0), atol=COLOR_TOLERANCE)
    np.testing.assert_allclose(ipf_rgb(identity, (1, 1, 1))[0], (0, 0, 1), atol=COLOR_TOLERANCE)


def test_ipf_keeps_shape_and_marks_missing_orientations():
    euler = np.zeros((2, 3, 3))
    euler[1, 2] = np.nan

    colors = ipf_rgb(euler, missing_color=(0.5, 0.5, 0.5))

    assert colors.shape == (2, 3, 3)
    np.testing.assert_allclose(colors[1, 2], (0.5, 0.5, 0.5))
    np.testing.assert_allclose(colors[0, 0], (1, 0, 0), atol=COLOR_TOLERANCE)


def test_ipf_rejects_bad_input():
    with pytest.raises(ValueError):
        ipf_rgb(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        ipf_rgb(np.zeros((1, 3)), direction=(0, 0, 0))


HEX_ANG = """# HEADER: Start
# XSTEP: 1.000000
# YSTEP: 0.866025
# GRID: HexGrid
# NCOLS_ODD: 3
# NCOLS_EVEN: 2
# NROWS: 3
# COLUMN_COUNT: 8
# COLUMN_HEADERS: phi1, PHI, phi2, x, y, IQ, CI, Phase index
# HEADER: End
  0.1 0.2 0.3   0.0 0.0     10 0.9 0
  0.4 0.5 0.6   1.0 0.0     11 0.8 0
  0.7 0.8 0.9   2.0 0.0     12 0.7 0
  1.0 1.1 1.2   0.5 0.866025 13 0.6 0
  1.3 1.4 1.5   1.5 0.866025 14 0.5 0
  1.6 1.7 1.8   0.0 1.73205  15 0.4 0
  1.9 2.0 2.1   1.0 1.73205  16 0.3 0
  2.2 2.3 2.4   2.0 1.73205  17 0.2 0
"""


def test_read_ang_resamples_hex_grid_by_nearest_point(tmp_path):
    path = tmp_path / "hex.ang"
    path.write_text(HEX_ANG)

    ebsd_map = read_ang(path)

    assert ebsd_map.step == 1.0
    assert ebsd_map.shape == (3, 3)  # y in {0, 1, 2}, x in {0, 1, 2}
    assert set(ebsd_map.properties) == {"IQ", "CI", "Phase index"}
    # Row 0 lies exactly on the first hex row.
    np.testing.assert_allclose(ebsd_map.properties["IQ"][0], [10, 11, 12])
    np.testing.assert_allclose(ebsd_map.euler[0, 0], [0.1, 0.2, 0.3], rtol=1e-6)
    # (x=0, y=1) is nearest to the shifted point (0.5, 0.866): IQ 13.
    assert ebsd_map.properties["IQ"][1, 0] == 13
    # Row 2 (y=2) is nearest to the third hex row (y=1.732).
    np.testing.assert_allclose(ebsd_map.properties["IQ"][2], [15, 16, 17])


def test_read_ang_without_column_headers_uses_tsl_defaults(tmp_path):
    path = tmp_path / "plain.ang"
    path.write_text(
        "\n".join(line for line in HEX_ANG.splitlines() if "COLUMN_HEADERS" not in line) + "\n"
    )

    ebsd_map = read_ang(path)

    assert {"IQ", "CI", "Phase index"} <= set(ebsd_map.properties)


def test_ang_to_ipf_follows_experiment_convention(tmp_path):
    """Pin the convention of the experimental maps without needing them.

    Verified once (2026-11-17) against the experimenters' OIM rendering "IPF [010]" of the real
    NiTi scan: our IPF along sample Y matched 62 % of its pixels within 0.1 RGB, IPF along X or Z
    at most 3.4 %.  The convention is: Euler angles in the file are Bunge radians, the IPF
    reference direction is sample Y (the loading direction), TSL color key, image row 0 is the
    smallest y (top of the scan).
    """
    blue = _euler_aligning((1, 1, 1))  # <111> along sample Y
    red = _euler_aligning((0, 0, 1))  # <001> along sample Y
    rows = []
    for line in HEX_ANG.splitlines():
        if line.startswith("#"):
            rows.append(line)
            continue
        columns = line.split()
        euler = blue if float(columns[4]) == 0.0 else red
        rows.append(" ".join([*(f"{angle:.6f}" for angle in euler), *columns[3:]]))
    path = tmp_path / "convention.ang"
    path.write_text("\n".join(rows) + "\n")

    colors = ipf_rgb(read_ang(path).euler)  # default reference direction = sample Y

    np.testing.assert_allclose(colors[0], [(0, 0, 1)] * 3, atol=COLOR_TOLERANCE)
    np.testing.assert_allclose(colors[1:].reshape(-1, 3), [(1, 0, 0)] * 6, atol=COLOR_TOLERANCE)
