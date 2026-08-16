"""Tests for the control variable transforms."""

from datetime import datetime

import numpy as np
import pytest

from barotropic.assimilation.cvt import (
    DiagonalCVT,
    GridScaledCVT,
    background_error_amplitude,
    background_error_spectrum,
    latitude_sigma,
    obs_density_sigma,
)
from barotropic.assimilation.observations import Observation, Observations
from barotropic.initialization import random_spectral_field, zero_spectral_field
from barotropic.transforms import Resolution, Sphere

from helpers import norm, report_inner_product_error


@pytest.fixture
def sphere():
    """Create a Sphere at T42 resolution for testing."""
    resolution = Resolution.from_gaussian_grid_number(32)
    return Sphere(resolution)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def test_diagonal_cvt_adjoint(sphere, rng):
    """
    Verify the adjoint of DiagonalCVT:

        <U chi, dx>_spec = <chi, U^T dx>_spec

    """
    sqrt_bn = background_error_amplitude(sphere)
    cvt = DiagonalCVT(sqrt_bn)

    chi = random_spectral_field(sphere, rng)
    dx = random_spectral_field(sphere, rng)
    u_chi = cvt.forward(chi)
    ut_dx = cvt.adjoint(dx)

    ip = sphere.spectral_inner_product
    lhs = ip(u_chi, dx)
    rhs = ip(chi, ut_dx)
    scale = max(norm(ip, u_chi) * norm(ip, dx), norm(ip, chi) * norm(ip, ut_dx))

    error = report_inner_product_error(lhs, rhs, scale, "<U chi, dx>", "<chi, U^T dx>")

    assert error < 1e-15


def test_cvts_agree_for_uniform_sigma(sphere, rng):
    """
    With a uniform sigma the grid scaling is a no-op, so GridScaledCVT
    must reduce exactly to DiagonalCVT. Both take the same spectral
    amplitude, so any difference means one of them is mishandling the
    weighting of the spectral coefficients.

    """
    amplitude = background_error_amplitude(sphere)
    diagonal = DiagonalCVT(amplitude)
    grid_scaled = GridScaledCVT(sphere, amplitude, np.ones(sphere.grid_shape))

    chi = random_spectral_field(sphere, rng)

    dx_diagonal = diagonal.forward(chi)
    dx_grid_scaled = grid_scaled.forward(chi)

    relative_error = np.max(np.abs(dx_grid_scaled - dx_diagonal)) / np.max(
        np.abs(dx_diagonal)
    )

    assert relative_error < 1e-13


@pytest.mark.parametrize("sigma_u", [3.0, 5.0])
def test_background_error_wind_calibration(sphere, sigma_u):
    """
    Verify that background_error_spectrum really is calibrated to the
    requested wind standard deviation.

    A random draw would need many samples to pin this down, so instead
    we build a deterministic vorticity field carrying exactly the same
    total spectral power as a draw of the background error: placing
    sqrt((2l+1) B_l) in each m = 0 coefficient gives sum_lm |dx_lm|^2 =
    sum_l (2l+1) B_l, matching the expected power of a random draw. The
    area-weighted mean of u^2 + v^2 for that field must then equal
    sigma_u^2.

    """
    b_n = background_error_spectrum(sphere, sigma_u=sigma_u)

    m0 = sphere.m == 0
    vrt = np.zeros(sphere.spec_shape, dtype=np.complex128)
    vrt[m0] = np.sqrt((2 * sphere.l[m0].astype(np.float64) + 1) * b_n[m0])

    u, v = sphere.vrtdiv_spec_to_uv_grid(
        vrt, np.zeros(sphere.spec_shape, dtype=np.complex128)
    )

    # Gaussian quadrature weights, the exact area element for this grid.
    weights = sphere.area_weights
    realised = np.sqrt(np.sum((u**2 + v**2) * weights) / np.sum(weights))

    assert abs(realised - sigma_u) / sigma_u < 1e-12


@pytest.mark.parametrize(
    "make_cvt", ["diagonal", "grid_scaled", "grid_scaled_latitude"]
)
def test_increments_have_zero_global_mean(sphere, rng, make_cvt):
    """
    The global mean vorticity on a closed sphere is identically zero,
    so no increment may modify it.

    The l = 0 coefficient of the amplitude is zero, so chi cannot
    introduce a global mean directly. GridScaledCVT however multiplies
    by a grid-space sigma, which reintroduces one unless it is
    projected out.

    """
    amplitude = background_error_amplitude(sphere)
    cvt = {
        "diagonal": lambda: DiagonalCVT(amplitude),
        "grid_scaled": lambda: GridScaledCVT(
            sphere, amplitude, np.ones(sphere.grid_shape)
        ),
        "grid_scaled_latitude": lambda: GridScaledCVT(
            sphere, amplitude, latitude_sigma(sphere)
        ),
    }[make_cvt]()

    dx = cvt.forward(random_spectral_field(sphere, rng))
    increment = sphere.spec_to_grid(dx)

    global_mean = np.sum(increment * sphere.area_weights) / np.sum(sphere.area_weights)

    assert abs(global_mean) < 1e-15 * np.std(increment)


def test_grid_scaled_cvt_does_not_modify_its_input(sphere, rng):
    """The projection in the adjoint must not mutate the caller's array."""
    cvt = GridScaledCVT(
        sphere, background_error_amplitude(sphere), latitude_sigma(sphere)
    )

    dj = random_spectral_field(sphere, rng)
    dj_original = dj.copy()
    cvt.adjoint(dj)

    assert np.array_equal(dj, dj_original)


@pytest.mark.parametrize("make_cvt", ["diagonal", "grid_scaled"])
def test_cvt_realises_requested_background_error(sphere, rng, make_cvt):
    """
    End-to-end check that a CVT built from background_error_amplitude
    actually realises the requested background error.

    Drawing chi from N(0, I) in control space and applying U must give
    increments whose implied wind standard deviation is sigma_u. This
    exercises the whole chain: the calibration of the variance
    spectrum, the square root, and the weighting of the half-spectrum
    storage by the spectral inner product and the real embedding. A
    sampling tolerance of 2% is used, which is an order of magnitude
    above the seed-to-seed spread at this sample size but well below
    the ~40% error produced by counting each m > 0 coefficient once
    rather than twice.

    """
    sigma_u = 5.0
    amplitude = background_error_amplitude(sphere, sigma_u=sigma_u)
    if make_cvt == "diagonal":
        cvt = DiagonalCVT(amplitude)
    else:
        cvt = GridScaledCVT(sphere, amplitude, np.ones(sphere.grid_shape))

    # Drawing z ~ N(0, I) in the real space seen by the optimizer and
    # extracting chi gives white noise in control space. The m = 0
    # coefficients are kept real so the increment is a real grid field.
    zero = zero_spectral_field(sphere)
    n = sphere.embed_spec_in_real(zero).size

    total = 0.0
    n_samples = 200
    for _ in range(n_samples):
        chi = sphere.extract_spec_from_real(rng.standard_normal(n))
        u, v = sphere.vrtdiv_spec_to_uv_grid(cvt.forward(chi), zero)
        total += np.sum((u**2 + v**2) * sphere.area_weights) / np.sum(
            sphere.area_weights
        )
    realised = np.sqrt(total / n_samples)

    assert abs(realised - sigma_u) / sigma_u < 0.02


def _wind_variance_from_unit_controls(sphere, cvt):
    """
    The background error variance of the wind implied by a CVT, found
    exactly by summing over the unit vectors of the real space seen by
    the optimizer.

    Returns the area-weighted global mean of the variance of u^2 + v^2,
    and the variance of vorticity at each grid point.

    """
    zero = zero_spectral_field(sphere)
    n = sphere.embed_spec_in_real(zero).size
    wind_variance = 0.0
    vrt_variance = np.zeros(sphere.grid_shape)
    for i in range(n):
        z = np.zeros(n)
        z[i] = 1.0
        dx = cvt.forward(sphere.extract_spec_from_real(z))
        u, v = sphere.vrtdiv_spec_to_uv_grid(dx, zero)
        wind_variance += np.sum((u**2 + v**2) * sphere.area_weights)
        vrt_variance += sphere.spec_to_grid(dx) ** 2
    return wind_variance / np.sum(sphere.area_weights), vrt_variance


@pytest.mark.parametrize("make_cvt", ["diagonal", "grid_scaled"])
def test_cvt_realises_requested_background_error_exactly(sphere, make_cvt):
    """
    Exact version of test_cvt_realises_requested_background_error.

    The control variable is white in the real space seen by the
    optimizer, so the expected wind variance is the sum over its unit
    vectors. With a uniform sigma this must equal sigma_u^2 to
    rounding, which catches a stray factor of 2 even if it only affects
    some of the modes.

    """
    sigma_u = 5.0
    amplitude = background_error_amplitude(sphere, sigma_u=sigma_u)
    if make_cvt == "diagonal":
        cvt = DiagonalCVT(amplitude)
    else:
        cvt = GridScaledCVT(sphere, amplitude, np.ones(sphere.grid_shape))

    wind_variance, _ = _wind_variance_from_unit_controls(sphere, cvt)

    assert abs(wind_variance - sigma_u**2) / sigma_u**2 < 1e-12


def test_latitude_sigma_modulates_background_error(sphere):
    """
    With latitude_sigma, the vorticity background error variance follows
    sigma^2, and the global wind error stays at sigma_u.

    Neither holds exactly, because the grid scaling is followed by a
    spectral truncation and the removal of the global mean, and these
    matter most where sigma is smallest, near the equator and the
    poles. Away from those the variance tracks sigma^2 to within a few
    percent.

    """
    sigma_u = 5.0
    sigma = latitude_sigma(sphere)
    cvt = GridScaledCVT(
        sphere, background_error_amplitude(sphere, sigma_u=sigma_u), sigma
    )

    wind_variance, vrt_variance = _wind_variance_from_unit_controls(sphere, cvt)

    assert abs(np.sqrt(wind_variance) - sigma_u) / sigma_u < 0.01

    # The variance is zonally uniform, so compare zonal means.
    ratio = (vrt_variance / sigma**2).mean(axis=1)
    band = (np.abs(sphere.lat_degrees) > 10) & (np.abs(sphere.lat_degrees) < 80)
    assert np.max(np.abs(ratio[band] / ratio[band].mean() - 1)) < 0.05


def _clustered_observations(rng: np.random.Generator) -> Observations:
    """Observations clustered into one hemisphere, so density varies."""
    observations = [
        Observation(
            time=datetime(2000, 1, 1, 0),
            lat=rng.uniform(low=20, high=70),
            lon=rng.uniform(low=180, high=300),
            platform="FM-00 NULL",
            obs_type="u_wind",
            value=rng.normal(loc=0, scale=5.0),
            sigma=2.5,
        )
        for _ in range(500)
    ]
    return Observations(observations, sigma_trunc=2)


@pytest.mark.parametrize("ratio", [1.0, 3.0, 10.0])
@pytest.mark.parametrize("which", ["latitude", "obs_density"])
def test_sigma_fields_are_normalised_and_preserve_contrast(sphere, rng, which, ratio):
    """
    A sigma field must satisfy two properties that let a user reason
    about it: an area-weighted mean square of 1.0, so that it reads as
    a multiple of the global average background error and leaves
    sigma_u in sole control of the overall level; and preservation of
    the requested contrast ratio, since normalisation is only a uniform
    rescaling.

    """
    if which == "latitude":
        sigma = latitude_sigma(sphere, midlat_to_tropics_ratio=ratio)
        # latitude_sigma is minimised at the equator and the poles, but
        # a Gaussian grid has no row at either, so the contrast the
        # grid can actually represent falls short of the requested one
        # (at N32 the nearest row to the equator is at 1.4 degrees).
        # Compare against the shape evaluated on this grid rather than
        # against the requested ratio.
        shape = np.abs(np.sin(2 * sphere.lat))
        expected_ratio = (1.0 + (ratio - 1.0) * shape.max()) / (
            1.0 + (ratio - 1.0) * shape.min()
        )
    else:
        # obs_density_sigma takes its extremes from the grid, so the
        # requested ratio is realised exactly.
        sigma = obs_density_sigma(
            sphere, _clustered_observations(rng), sparse_to_dense_ratio=ratio
        )
        expected_ratio = ratio

    mean_square = np.sum(sigma**2 * sphere.area_weights) / np.sum(sphere.area_weights)
    assert abs(mean_square - 1.0) < 1e-12

    assert abs(sigma.max() / sigma.min() - expected_ratio) < 1e-10


def test_obs_density_sigma_is_larger_where_observations_are_sparse(sphere, rng):
    """
    B is the forecast error covariance, so it must be *smaller* where
    observations are dense: they shrink the analysis error and the next
    forecast inherits that. This is the direction of the modulation,
    which no normalisation or contrast test would catch if it were
    flipped.

    """
    observations = _clustered_observations(rng)
    sigma = obs_density_sigma(sphere, observations)

    lon, lat = np.meshgrid(sphere.lon_degrees, sphere.lat_degrees)
    # _clustered_observations puts everything in 20-70N, 180-300E.
    observed = (lat > 20) & (lat < 70) & (lon > 180) & (lon < 300)

    assert sigma[observed].mean() < sigma[~observed].mean()
    # The contrast should be substantial, not marginal.
    assert sigma[observed].mean() < 0.9 * sigma[~observed].mean()


def test_grid_scaled_cvt_adjoint(sphere, rng):
    """
    Verify the adjoint of GridScaledCVT:

        <U chi, dx>_spec = <chi, U^T dx>_spec

    """
    spec_corr = background_error_amplitude(sphere)
    sigma = latitude_sigma(sphere)
    cvt = GridScaledCVT(sphere, spec_corr, sigma)

    chi = random_spectral_field(sphere, rng)
    dx = random_spectral_field(sphere, rng)
    u_chi = cvt.forward(chi)
    ut_dx = cvt.adjoint(dx)

    ip = sphere.spectral_inner_product
    lhs = ip(u_chi, dx)
    rhs = ip(chi, ut_dx)
    scale = max(norm(ip, u_chi) * norm(ip, dx), norm(ip, chi) * norm(ip, ut_dx))

    error = report_inner_product_error(lhs, rhs, scale, "<U chi, dx>", "<chi, U^T dx>")

    assert error < 1e-15
