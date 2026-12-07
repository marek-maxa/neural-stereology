import numpy as np
import pytest
from orix.quaternion import Orientation, symmetry
from scipy.spatial.transform import Rotation

from neural_stereology.inputs import (
    cramer_rao_std,
    estimate_kappa,
    expected_tilt,
    sample_orientations,
    tilt,
    tilt_variance,
)


def _random_euler(n, seed):
    return sample_orientations(n, kappa=0.0, seed=seed)


def _euler_aligning(crystal_direction, sample_direction):
    """Bunge Euler angles of an orientation g with g @ sample_direction ∥ crystal_direction."""
    rotation, _ = Rotation.align_vectors([crystal_direction], [sample_direction])
    return Orientation.from_matrix(rotation.as_matrix()).to_euler()[0]


@pytest.mark.parametrize(
    "crystal_direction,expected",
    [((0, 0, 1), 1 / np.sqrt(3)), ((1, 0, 1), np.sqrt(2 / 3)), ((1, 1, 1), 1.0), ((-1, 1, -1), 1.0)],
)
def test_tilt_is_cosine_to_nearest_111(crystal_direction, expected):
    euler = _euler_aligning(crystal_direction, (0, 0, 1))
    assert tilt(euler) == pytest.approx(expected, abs=1e-12)


def test_tilt_uses_the_given_loading_direction():
    euler = _euler_aligning((1, 1, 1), (0, 1, 0))
    assert tilt(euler, loading=(0, 2, 0)) == pytest.approx(1.0, abs=1e-12)
    assert tilt(euler) < 1.0


def test_tilt_matches_maximum_over_cubic_symmetry():
    """Definition of the paper: max over the 24 cubic rotations S of v · (S G u)."""
    euler = _random_euler(200, seed=0)
    matrices = Orientation.from_euler(euler).to_matrix()
    symmetries = symmetry.O.to_matrix()
    assert symmetries.shape == (24, 3, 3)
    u, v = np.array([0, 0, 1.0]), np.ones(3) / np.sqrt(3)
    by_definition = np.einsum("i,sij,njk,k->ns", v, symmetries, matrices, u).max(axis=1)
    np.testing.assert_allclose(tilt(euler), by_definition, atol=1e-12)


def test_tilt_is_invariant_under_rotation_about_loading():
    """Fiber texture: G -> G R_u(alpha) leaves G u, and therefore the tilt, unchanged."""
    euler = _random_euler(100, seed=1)
    matrices = Orientation.from_euler(euler).to_matrix()
    spin = Rotation.from_rotvec([0, 0, 0.83]).as_matrix()
    rotated = Orientation.from_matrix(matrices @ spin).to_euler()
    np.testing.assert_allclose(tilt(rotated), tilt(euler), atol=1e-12)


def test_tilt_keeps_shape_and_propagates_nan():
    euler = _random_euler(6, seed=2).reshape(2, 3, 3)
    euler[0, 1] = np.nan
    result = tilt(euler)
    assert result.shape == (2, 3)
    assert np.isnan(result[0, 1]) and np.isfinite(np.delete(result.ravel(), 1)).all()
    with pytest.raises(ValueError):
        tilt(np.zeros((4, 2)))


def test_moments_without_texture_are_exact():
    # d uniform on the sphere: E|d_i| = 1/2, so E[t] = sqrt(3)/2.
    assert expected_tilt(0.0) == pytest.approx(np.sqrt(3) / 2, abs=1e-12)
    # E[t^2] = (3 E[d_1^2] + 6 E|d_1 d_2|) / 3 = 1/3 + 4/(3 pi).
    assert tilt_variance(0.0) == pytest.approx(1 / 3 + 4 / (3 * np.pi) - 3 / 4, abs=1e-12)


def test_moments_for_strong_texture():
    # Near [111] the tilt is uniform on (sqrt(2/3), 1], so 1 - t is nearly exponential.
    assert expected_tilt(200.0) == pytest.approx(1 - 1 / 200, abs=1e-9)
    assert tilt_variance(200.0) == pytest.approx(1 / 200**2, rel=1e-6)


def test_moments_accept_arrays_and_are_monotone():
    kappa = np.linspace(0, 60, 25)
    mean, variance = expected_tilt(kappa), tilt_variance(kappa)
    assert mean.shape == variance.shape == kappa.shape
    assert np.all(np.diff(mean) > 0) and np.all(np.diff(variance) < 0)
    # The variance is the derivative of the mean (exponential family).
    h = 1e-4
    assert (expected_tilt(20 + h) - expected_tilt(20 - h)) / (2 * h) == pytest.approx(tilt_variance(20.0), rel=1e-6)
    with pytest.raises(ValueError):
        expected_tilt(-1.0)


def test_sampler_is_reproducible_and_seeds_are_independent():
    first = sample_orientations(50, 15.0, seed=[3, 7])
    np.testing.assert_array_equal(first, sample_orientations(50, 15.0, seed=[3, 7]))
    assert not np.array_equal(first, sample_orientations(50, 15.0, seed=[3, 8]))
    assert first.shape == (50, 3)
    assert np.all(first >= 0) and np.all(first[:, [0, 2]] < 2 * np.pi) and np.all(first[:, 1] <= np.pi)
    assert sample_orientations(0, 15.0, seed=1).shape == (0, 3)
    with pytest.raises(ValueError):
        sample_orientations(5, -2.0, seed=1)


@pytest.mark.parametrize("kappa", [0.0, 10.0, 40.0])
def test_sampler_reproduces_model_moments(kappa):
    n = 40_000
    t = tilt(sample_orientations(n, kappa, seed=11))
    standard_error = np.sqrt(tilt_variance(kappa) / n)
    assert abs(t.mean() - expected_tilt(kappa)) < 4 * standard_error
    assert t.var() == pytest.approx(tilt_variance(kappa), rel=0.05)


def test_sampler_without_texture_is_uniform():
    # Uniform orientations: every sample axis is uniform on the sphere in crystal coordinates.
    matrices = Orientation.from_euler(sample_orientations(40_000, 0.0, seed=5)).to_matrix()
    np.testing.assert_allclose(matrices.mean(axis=0), 0.0, atol=0.015)
    np.testing.assert_allclose((matrices**2).mean(axis=0), 1 / 3, atol=0.01)


def test_sampler_follows_the_loading_direction():
    euler = sample_orientations(5_000, 30.0, seed=4, loading=(1, 0, 0))
    assert tilt(euler, loading=(1, 0, 0)).mean() == pytest.approx(expected_tilt(30.0), abs=0.003)
    assert tilt(euler).mean() < 0.9


@pytest.mark.parametrize("kappa", [5.0, 20.0, 35.0])
def test_mle_recovers_kappa_within_cramer_rao(kappa):
    n = 40_000
    estimate = estimate_kappa(tilt(sample_orientations(n, kappa, seed=21)))
    assert abs(estimate - kappa) < 4 * cramer_rao_std(kappa, n)


def test_mle_attains_cramer_rao_bound_for_one_section():
    """42 grains per section (THEORY): spread of the MLE is close to the bound of 3.5 at kappa = 20."""
    t = tilt(sample_orientations(42 * 2000, 20.0, seed=8)).reshape(2000, 42)
    estimates = np.array([estimate_kappa(row) for row in t[:400]])
    assert cramer_rao_std(20.0, 42) == pytest.approx(3.47, abs=0.01)
    assert estimates.std() == pytest.approx(cramer_rao_std(20.0, 42), rel=0.2)


def test_mle_boundaries_and_missing_values():
    assert estimate_kappa(np.full(10, 0.7)) == 0.0
    assert estimate_kappa(np.full(10, 1.0), kappa_max=300.0) == 300.0
    t = tilt(sample_orientations(500, 12.0, seed=2))
    with_gaps = np.concatenate([t, [np.nan, np.nan]])
    assert estimate_kappa(with_gaps) == pytest.approx(estimate_kappa(t))
    # Repeating every value (pixels of equally large grains) does not change the estimate.
    assert estimate_kappa(np.repeat(t, 3)) == pytest.approx(estimate_kappa(t), abs=1e-6)
    with pytest.raises(ValueError):
        estimate_kappa(np.array([np.nan]))
