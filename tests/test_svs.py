"""Tests for the singular vector calculation and its norms."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from barotropic.initialization import barotropic_decay, random_spectral_field
from barotropic.regions import latitude_band_mask
from barotropic.svs import (
    EnergyNorm,
    EnstrophyNorm,
    LocalEnergyNorm,
    LocalEnstrophyNorm,
    SVResult,
    Svs,
    norm_of,
)
from barotropic.time import Window
from barotropic.transforms import Resolution, Sphere

from helpers import norm as vector_norm
from helpers import report_inner_product_error

#: The start time used for optimization windows in the tests.
T0 = datetime(2000, 1, 1)


def _make_sphere():
    """Create a Sphere at T42 resolution for testing."""
    resolution = Resolution.from_gaussian_grid_number(32)
    return Sphere(resolution)


def _random_field(sphere, rng, modes):
    """
    A random spectral field truncated to l <= 20, so that quadratic
    products are integrated exactly on the grid, optionally restricted
    to only the m = 0 or only the m > 0 coefficients.
    """
    x = random_spectral_field(sphere, rng, truncation=20)
    if modes == "m=0":
        x[sphere.m > 0] = 0
    elif modes == "m>0":
        x[sphere.m == 0] = 0
    return x


def _relative_error(a, b):
    return abs(a - b) / max(abs(a), abs(b))


@pytest.mark.parametrize("modes", ["all", "m=0", "m>0"])
def test_enstrophy_norm_matches_grid_integral(modes):
    """
    Verify the enstrophy norm equals the grid-space integral of
    squared vorticity over the unit sphere:

        <x, E(x)>_spec = sum(area_weights * vrt_grid**2)
    """
    sphere = _make_sphere()
    rng = np.random.default_rng(42)
    norm = EnstrophyNorm(sphere)

    x = _random_field(sphere, rng, modes)
    vrt_grid = sphere.spec_to_grid(x)

    spectral = sphere.spectral_inner_product(x, norm.forward(x))
    grid = np.sum(sphere.area_weights * vrt_grid**2)
    assert _relative_error(spectral, grid) < 1e-12


@pytest.mark.parametrize("modes", ["all", "m=0", "m>0"])
def test_energy_norm_matches_grid_integral(modes):
    """
    Verify the energy norm equals the grid-space integral of squared
    wind speed over the unit sphere:

        <x, E(x)>_spec = sum(area_weights * (u_grid**2 + v_grid**2))
    """
    sphere = _make_sphere()
    rng = np.random.default_rng(42)
    norm = EnergyNorm(sphere)

    x = _random_field(sphere, rng, modes)
    u_grid, v_grid = sphere.vrtdiv_spec_to_uv_grid(x, np.zeros_like(x))

    spectral = sphere.spectral_inner_product(x, norm.forward(x))
    grid = np.sum(sphere.area_weights * (u_grid**2 + v_grid**2))
    assert _relative_error(spectral, grid) < 1e-12


@pytest.mark.parametrize("norm_class", [EnstrophyNorm, EnergyNorm])
def test_norm_inverse_half_consistent(norm_class):
    """
    Verify that applying the inverse square root twice undoes the
    full norm, for all coefficients with l > 0.
    """
    sphere = _make_sphere()
    rng = np.random.default_rng(42)
    norm = norm_class(sphere)

    x = random_spectral_field(sphere, rng)
    y = norm.inverse_half(norm.inverse_half(norm.forward(x)))
    np.testing.assert_allclose(y[sphere.l > 0], x[sphere.l > 0], rtol=1e-12)


def _masked_enstrophy(sphere, mask, x):
    vrt_grid = sphere.spec_to_grid(x)
    return np.sum(sphere.area_weights * mask * vrt_grid**2)


def _masked_energy(sphere, mask, x):
    u_grid, v_grid = sphere.vrtdiv_spec_to_uv_grid(x, np.zeros_like(x))
    return np.sum(sphere.area_weights * mask * (u_grid**2 + v_grid**2))


@pytest.mark.parametrize("local_class", [LocalEnstrophyNorm, LocalEnergyNorm])
def test_local_norm_symmetric(local_class):
    """
    Verify the localized norm operator is symmetric with respect to the
    sphere's spectral inner product:

        <C(x), y>_spec = <x, C(y)>_spec
    """
    sphere = _make_sphere()
    rng = np.random.default_rng(42)
    norm = local_class(sphere, latitude_band_mask(sphere, 30, 70, taper_width=10))

    x = random_spectral_field(sphere, rng, truncation=20)
    y = random_spectral_field(sphere, rng, truncation=20)
    cx = norm.forward(x)
    cy = norm.forward(y)

    ip = sphere.spectral_inner_product
    ip_left = ip(cx, y)
    ip_right = ip(x, cy)
    scale = max(
        vector_norm(ip, cx) * vector_norm(ip, y),
        vector_norm(ip, x) * vector_norm(ip, cy),
    )
    error = report_inner_product_error(
        ip_left, ip_right, scale, "<C(x), y>", "<x, C(y)>"
    )
    assert error < 1e-15


@pytest.mark.parametrize(
    "local_class, masked_integral",
    [(LocalEnstrophyNorm, _masked_enstrophy), (LocalEnergyNorm, _masked_energy)],
)
def test_local_norm_matches_grid_integral(local_class, masked_integral):
    """
    Verify the localized norm equals the mask-weighted grid-space
    integral of the enstrophy or energy density over the unit sphere.
    """
    sphere = _make_sphere()
    rng = np.random.default_rng(42)
    mask = latitude_band_mask(sphere, 30, 70, taper_width=10)
    norm = local_class(sphere, mask)

    x = random_spectral_field(sphere, rng, truncation=20)

    spectral = sphere.spectral_inner_product(x, norm.forward(x))
    grid = masked_integral(sphere, mask, x)
    assert _relative_error(spectral, grid) < 1e-12


@pytest.mark.parametrize(
    "local_class, global_class",
    [(LocalEnstrophyNorm, EnstrophyNorm), (LocalEnergyNorm, EnergyNorm)],
)
def test_local_norm_unit_mask_matches_global(local_class, global_class):
    """
    Verify that a localized norm with a mask of ones is the same
    operator as the corresponding global diagonal norm.
    """
    sphere = _make_sphere()
    rng = np.random.default_rng(42)
    local_norm = local_class(sphere, np.ones(sphere.grid_shape))
    global_norm = global_class(sphere)

    x = random_spectral_field(sphere, rng, truncation=20)
    expected = global_norm.forward(x)
    np.testing.assert_allclose(
        local_norm.forward(x), expected, rtol=0, atol=1e-12 * np.abs(expected).max()
    )


def test_local_norm_rejects_wrong_mask_shape():
    """A mask that does not match the grid is rejected."""
    sphere = _make_sphere()
    with pytest.raises(ValueError):
        LocalEnergyNorm(sphere, np.ones((3, 4)))


def _initial_condition(sphere):
    """A spectral vorticity initial condition for the trajectory."""
    return sphere.grid_to_spec(barotropic_decay(sphere))


@pytest.mark.parametrize(
    "length",
    [timedelta(0), timedelta(hours=-1), timedelta(minutes=45)],
    ids=["zero", "negative", "not-a-multiple"],
)
def test_svs_rejects_invalid_window_length(length):
    """The optimization window must be a positive whole number of steps."""
    sphere = Sphere(Resolution.from_gaussian_grid_number(16))
    norm = EnergyNorm(sphere)
    with pytest.raises(ValueError):
        Svs(
            sphere,
            _initial_condition(sphere),
            Window(T0, length),
            timedelta(seconds=1800),
            norm,
            norm,
        )


def test_svs_trajectory():
    """
    The trajectory is saved at every time step of the optimization
    window and starts from the initial condition.
    """
    sphere = Sphere(Resolution.from_gaussian_grid_number(16))
    time_step = timedelta(seconds=1800)
    window = Window(T0, timedelta(hours=2))
    norm = EnergyNorm(sphere)
    initial_condition = _initial_condition(sphere)
    svs = Svs(sphere, initial_condition, window, time_step, norm, norm)

    num_steps = window.length // time_step
    expected_times = {T0 + n * time_step for n in range(num_steps + 1)}
    assert set(svs.trajectory) == expected_times
    np.testing.assert_array_equal(svs.trajectory[T0].vrt_spec, initial_condition)


def test_solve():
    """
    Verify the singular vectors returned by Svs.solve:

    - singular values are in descending order,
    - initial SVs are orthonormal in the initial time norm,
    - evolved SVs are orthogonal in the final time norm, and the final
      time norm growth of each SV is its squared singular value, to
      within the solver tolerance.

    A localized final time norm is used, so that the final time norm
    differs from the initial time norm.
    """
    sphere = Sphere(Resolution.from_gaussian_grid_number(16))
    time_step = timedelta(seconds=1800)
    window = Window(T0, timedelta(hours=12))

    initial_norm = EnergyNorm(sphere)
    final_norm = LocalEnergyNorm(sphere, latitude_band_mask(sphere, 30, 70))
    svs = Svs(
        sphere,
        _initial_condition(sphere),
        window,
        time_step,
        initial_norm,
        final_norm,
    )
    tol = 1e-6
    result = svs.solve(3, np.random.default_rng(42), tol=tol)

    sigma = result.singular_values
    assert np.all(np.diff(sigma) <= 0)

    x = result.initial_svs_spec
    initial_gram = np.array(
        [
            [sphere.spectral_inner_product(a, initial_norm.forward(b)) for b in x]
            for a in x
        ]
    )
    np.testing.assert_allclose(initial_gram, np.eye(3), atol=1e-10)

    y = [svs.forward_model(a) for a in x]
    final_gram = np.array(
        [
            [sphere.spectral_inner_product(a, final_norm.forward(b)) for b in y]
            for a in y
        ]
    )
    np.testing.assert_allclose(
        final_gram, np.diag(sigma**2), rtol=10 * tol, atol=10 * tol * sigma[0] ** 2
    )


def _synthetic_result(sphere, num_svs=5):
    """
    An SVResult with synthetic singular vectors that are orthonormal in
    the energy norm, built without solving for singular vectors.
    """
    norm = EnergyNorm(sphere)
    # Unit vectors in the norm-transformed space, using the real part
    # of distinct m = 0, l > 0 coefficients, mapped back to vorticity.
    indices = np.flatnonzero((sphere.m == 0) & (sphere.l > 0))[:num_svs]
    unit = np.zeros((num_svs,) + sphere.spec_shape, dtype=np.complex128)
    unit[np.arange(num_svs), indices] = 1.0
    initial_svs = norm.inverse_half(unit)
    return SVResult(
        sphere, Window(T0, timedelta(hours=12)), np.ones(num_svs), initial_svs, norm, 5
    )


def test_norm_of():
    """Verify norm_of gives the square root of the grid-space integral."""
    sphere = _make_sphere()
    rng = np.random.default_rng(42)
    x = random_spectral_field(sphere, rng, truncation=20)
    mask = np.ones(sphere.grid_shape)
    expected = np.sqrt(_masked_energy(sphere, mask, x))
    assert _relative_error(norm_of(EnergyNorm(sphere), x), expected) < 1e-12


def test_sv_perturbation_amplitude():
    """Each single-SV perturbation has size exactly amplitude."""
    sphere = _make_sphere()
    result = _synthetic_result(sphere)
    amplitude = 3.7
    for k in range(result.num_svs):
        pert = result.sv_perturbation(k, amplitude)
        size = norm_of(result.initial_norm, pert.dvrt_spec)
        assert _relative_error(size, amplitude) < 1e-12


def test_sampled_perturbation():
    """
    Verify the sampled perturbation is the documented combination of
    the singular vectors, and that its RMS size is amplitude.
    """
    sphere = _make_sphere()
    result = _synthetic_result(sphere)
    amplitude = 3.7

    pert = result.sampled_perturbation(np.random.default_rng(7), amplitude)
    coeffs = np.random.default_rng(7).standard_normal(result.num_svs)
    expected = (
        amplitude
        / np.sqrt(result.num_svs)
        * (coeffs[:, np.newaxis] * result.initial_svs_spec).sum(axis=0)
    )
    np.testing.assert_allclose(pert.dvrt_spec, expected, rtol=1e-12)

    rng = np.random.default_rng(42)
    sizes = np.array(
        [
            norm_of(
                result.initial_norm,
                result.sampled_perturbation(rng, amplitude).dvrt_spec,
            )
            for _ in range(2000)
        ]
    )
    assert _relative_error(np.sqrt(np.mean(sizes**2)), amplitude) < 0.05


def test_random_perturbation():
    """
    Verify the random perturbation has size exactly amplitude, no
    global mean, and real m = 0 coefficients.
    """
    sphere = _make_sphere()
    result = _synthetic_result(sphere)
    amplitude = 3.7
    pert = result.random_perturbation(np.random.default_rng(42), amplitude).dvrt_spec

    assert _relative_error(norm_of(result.initial_norm, pert), amplitude) < 1e-12
    assert np.all(pert[sphere.l == 0] == 0)
    assert np.all(pert[sphere.m == 0].imag == 0)


def test_solve_unit_svs_at_default_tolerance():
    """
    Verify that the initial SVs are orthonormal in the initial time norm
    at the default (loose) solver tolerance. The size of the SV
    perturbations relies on this, so it must not depend on convergence.
    """
    sphere = Sphere(Resolution.from_gaussian_grid_number(16))
    time_step = timedelta(seconds=1800)
    window = Window(T0, timedelta(hours=12))

    norm = EnergyNorm(sphere)
    svs = Svs(sphere, _initial_condition(sphere), window, time_step, norm, norm)
    x = svs.solve(3, np.random.default_rng(42)).initial_svs_spec

    gram = np.array(
        [[sphere.spectral_inner_product(a, norm.forward(b)) for b in x] for a in x]
    )
    assert np.abs(gram - np.eye(3)).max() < 1e-10
