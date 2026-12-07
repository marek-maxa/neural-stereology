"""Fiber texture model of the cell orientations and estimation of its parameter kappa.

Model (Kornijčuk et al. 2025, eq. 2.2, with v = <111>): the orientation ``G`` of a cell
(Bunge, passive, sample-to-crystal) has density with respect to the uniform distribution

    f(G) ∝ exp(kappa * t(G)),    t(G) = max_S  v · (S G u),

where ``u`` is the loading direction in the sample frame, ``v = (1, 1, 1) / sqrt(3)`` a
crystal direction and ``S`` runs over the 24 cubic rotations.  ``t`` is the cosine of the
angle between the loading direction and the nearest <111> crystal direction, so
``kappa = 0`` is no texture and a large ``kappa`` aligns <111> with the loading direction.

Closed form of the tilt.  The cubic rotations map ``v`` onto all eight body diagonals
``(±1, ±1, ±1) / sqrt(3)``, hence with ``d = G u`` (loading direction in crystal coordinates)

    t = (|d_1| + |d_2| + |d_3|) / sqrt(3)  ∈  [1 / sqrt(3), 1].

Estimation.  ``t`` depends on ``G`` only through ``d``, which is uniform on the sphere for
uniformly distributed orientations.  The tilts of independent cells therefore form a
one-parameter exponential family ``p(t | kappa) ∝ exp(kappa * t) h(t)`` whose sufficient
statistic is the mean tilt; the maximum likelihood estimate solves
``mean(t) = E_kappa[t]``.  Moments ``E_kappa[t]`` and ``Var_kappa[t]`` are integrals over
the sphere and are computed by Gauss–Legendre quadrature (deterministic, no sampling).

The direction ``v = <111>`` is fixed: the closed form above holds only for it and the
model of the paper uses no other.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from orix.quaternion import Orientation
from scipy.optimize import brentq

# Nodes per angle of the quadrature over one octant of the sphere.  With 200 nodes the
# mean tilt is accurate to better than 1e-9 for kappa up to 1000 (see tests).
_QUADRATURE_NODES = 200
# Proposals drawn on top of the expected number needed, so that one batch usually suffices.
_PROPOSAL_MARGIN = 1.2
_UNIFORM_MEAN_TILT = np.sqrt(3.0) / 2.0  # E_0[t], exact


def tilt(
    euler: np.ndarray,
    loading: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Return the tilt ``t`` for Euler angles of shape ``(..., 3)`` (Bunge, radians).

    ``loading`` is the loading direction in the sample frame (normalization not required).
    Entries whose Euler angles contain NaN give NaN, so orientation maps can be passed as is.
    """
    euler = np.asarray(euler, dtype=float)
    if euler.shape[-1] != 3:
        raise ValueError("Euler angles must have a trailing dimension of size 3.")
    loading = _unit_vector(loading)

    flat = euler.reshape(-1, 3)
    valid = np.all(np.isfinite(flat), axis=1)
    result = np.full(flat.shape[0], np.nan)
    if valid.any():
        matrices = Orientation.from_euler(flat[valid]).to_matrix()
        result[valid] = _tilt_of_crystal_direction(matrices @ loading)
    return result.reshape(euler.shape[:-1])


def sample_orientations(
    n: int,
    kappa: float,
    seed=None,
    loading: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Draw ``n`` independent orientations from the texture model.

    Returns Bunge Euler angles in radians, shape ``(n, 3)``, the format of the generator's
    ``orientation`` input.  ``seed`` is passed to ``numpy.random.default_rng``: an integer
    for a single call, or a sequence such as ``[dataset_seed, sample_index]`` to get
    independent, individually reproducible streams for the samples of a dataset.

    Rejection sampling: a uniformly distributed orientation is accepted with probability
    ``exp(kappa * (t - 1))`` (``t <= 1``), which gives exactly the density of the model.
    """
    if n < 0:
        raise ValueError("n must be non-negative.")
    _check_kappa(kappa)
    loading = _unit_vector(loading)
    rng = np.random.default_rng(seed)
    acceptance = _acceptance_probability(kappa)

    accepted: list[np.ndarray] = []
    missing = n
    while missing > 0:
        batch = int(np.ceil(_PROPOSAL_MARGIN * missing / acceptance)) + 16
        # A normalized 4D Gaussian vector is a uniformly distributed unit quaternion.
        quaternions = rng.normal(size=(batch, 4))
        quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
        proposals = Orientation(quaternions)
        t = _tilt_of_crystal_direction(proposals.to_matrix() @ loading)
        keep = rng.uniform(size=batch) <= np.exp(kappa * (t - 1.0))
        accepted.append(proposals[keep].to_euler()[:missing])
        missing -= len(accepted[-1])
    return np.concatenate(accepted) if accepted else np.empty((0, 3))


def expected_tilt(kappa: float | np.ndarray) -> float | np.ndarray:
    """Return ``E_kappa[t]`` (increasing in ``kappa``, from ``sqrt(3)/2`` towards 1)."""
    return _moments(kappa)[0]


def tilt_variance(kappa: float | np.ndarray) -> float | np.ndarray:
    """Return ``Var_kappa[t]``, the Fisher information about ``kappa`` in one orientation."""
    return _moments(kappa)[1]


def estimate_kappa(t: np.ndarray, kappa_max: float = 1000.0) -> float:
    """Maximum likelihood estimate of ``kappa`` from tilt values.

    Solves ``mean(t) = E_kappa[t]`` on ``[0, kappa_max]``; NaN values are ignored.  A mean
    tilt below the uniform value gives 0 (the model has ``kappa >= 0``) and a mean tilt
    above ``E_kappa_max[t]`` gives ``kappa_max``.

    The estimate is the MLE when every value is one independent cell (one tilt per grain).
    Passing the tilt of every pixel of a map instead weights the grains by their section
    area: still consistent under independent marking, but with a larger variance, and the
    Cramér–Rao bound for the number of grains does not describe it.
    """
    t = np.asarray(t, dtype=float)
    t = t[np.isfinite(t)]
    if t.size == 0:
        raise ValueError("No finite tilt values.")
    mean = float(t.mean())
    if mean <= _UNIFORM_MEAN_TILT:
        return 0.0
    if mean >= expected_tilt(kappa_max):
        return float(kappa_max)
    return float(brentq(lambda kappa: expected_tilt(kappa) - mean, 0.0, kappa_max, xtol=1e-8))


def cramer_rao_std(kappa: float | np.ndarray, n: int) -> float | np.ndarray:
    """Lower bound ``1 / sqrt(n Var_kappa[t])`` on the standard deviation of any unbiased
    estimate of ``kappa`` from ``n`` independent orientations."""
    if n <= 0:
        raise ValueError("n must be positive.")
    return 1.0 / np.sqrt(n * tilt_variance(kappa))


def _tilt_of_crystal_direction(d: np.ndarray) -> np.ndarray:
    return np.abs(d).sum(axis=-1) / np.sqrt(3.0)


def _unit_vector(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,) or not np.linalg.norm(vector) > 0:
        raise ValueError("loading must be a non-zero 3-vector.")
    return vector / np.linalg.norm(vector)


def _check_kappa(kappa) -> None:
    if not np.all(np.isfinite(kappa)) or np.any(np.asarray(kappa) < 0):
        raise ValueError("kappa must be finite and non-negative.")


@lru_cache(maxsize=1)
def _octant_quadrature() -> tuple[np.ndarray, np.ndarray]:
    """Tilt values and weights (summing to 1) of a quadrature rule for the uniform
    distribution on the sphere.

    ``t`` depends only on ``|d_i|``, so one octant suffices.  It is parametrized by the
    polar angle theta and the azimuth phi, both in ``[0, pi/2]``, with area element
    ``sin(theta) dtheta dphi``; inside the octant ``t`` is smooth, so the tensor
    Gauss–Legendre rule converges fast.
    """
    nodes, weights = np.polynomial.legendre.leggauss(_QUADRATURE_NODES)
    angles = (nodes + 1.0) * np.pi / 4.0
    theta, phi = np.meshgrid(angles, angles, indexing="ij")
    t = (np.sin(theta) * (np.cos(phi) + np.sin(phi)) + np.cos(theta)) / np.sqrt(3.0)
    area = np.outer(weights * np.sin(angles), weights)
    return t.ravel(), (area / area.sum()).ravel()


def _exponential_weights(kappa) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature tilts and weights times ``exp(kappa (t - 1))``; kappa on the leading axis.

    The shift by 1 keeps the exponential in ``(0, 1]`` and cancels in all ratios.
    """
    _check_kappa(kappa)
    t, weights = _octant_quadrature()
    kappa = np.asarray(kappa, dtype=float)
    return t, weights * np.exp(kappa[..., None] * (t - 1.0))


def _moments(kappa):
    t, weighted = _exponential_weights(kappa)
    total = weighted.sum(axis=-1)
    mean = (weighted * t).sum(axis=-1) / total
    variance = (weighted * (t - mean[..., None]) ** 2).sum(axis=-1) / total
    if np.ndim(kappa) == 0:
        return float(mean), float(variance)
    return mean, variance


def _acceptance_probability(kappa: float) -> float:
    """Probability that the rejection sampler accepts a uniform proposal."""
    return float(_exponential_weights(kappa)[1].sum())
