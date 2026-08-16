"""Tests for the bilinear interpolation and its adjoint."""

import numpy as np
import pytest

from barotropic.assimilation.interpolation import (
    bilinear_interp,
    bilinear_interp_adjoint,
    compute_weights_geo,
    nearest_grid_indices,
)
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


def test_bilinear_interp_adjoint(sphere, rng):
    """
    Verify the adjoint of bilinear interpolation:

        <H f, y>_obs = <f, H^T y>_grid

    where _obs is the Euclidean inner product in observation space
    and _grid is the unweighted gridpoint inner product.
    """
    n_obs = 100
    grid_shape = sphere.grid_shape

    # Random observation locations covering the whole globe, including the
    # longitude gap between the last grid column and 360 degrees, and
    # longitudes given in the [-180, 0) convention
    lon_obs = rng.uniform(-180, 360, size=n_obs)
    lat_obs = rng.uniform(sphere.lat_degrees[-1], sphere.lat_degrees[0], size=n_obs)

    # Compute interpolation weights
    indices, weights = compute_weights_geo(
        lon_obs, lat_obs, sphere.lon_degrees, sphere.lat_degrees
    )

    # Random grid field and observation-space vector
    f_grid = rng.normal(size=grid_shape)
    y_obs = rng.normal(size=n_obs)

    # Forward: grid -> obs
    Hf = bilinear_interp(f_grid, indices, weights)

    # Adjoint: obs -> grid
    HTy = bilinear_interp_adjoint(y_obs, indices, weights, grid_shape)

    # Inner product test
    lhs = np.sum(Hf * y_obs)
    rhs = np.sum(f_grid * HTy)

    scale = max(
        norm(np.dot, Hf) * norm(np.dot, y_obs),
        norm(np.vdot, f_grid) * norm(np.vdot, HTy),
    )
    error = report_inner_product_error(
        lhs, rhs, scale, "<H f, y>_obs", "<f, H^T y>_grid"
    )

    assert error < 1e-15


def _interp(sphere, grid_field, lon_obs, lat_obs):
    """Interpolate a grid field to the given locations."""
    indices, weights = compute_weights_geo(
        np.asarray(lon_obs, dtype=np.float64),
        np.asarray(lat_obs, dtype=np.float64),
        sphere.lon_degrees,
        sphere.lat_degrees,
    )
    return bilinear_interp(grid_field, indices, weights)


def _lon_only_field(sphere, rng):
    """A random field that varies in longitude but not in latitude."""
    column_values = rng.normal(size=sphere.grid_shape[1])
    return np.broadcast_to(column_values, sphere.grid_shape).copy(), column_values


def test_bilinear_interp_exact_at_longitude_nodes(sphere, rng):
    """
    Interpolating to grid longitudes reproduces the grid values, for
    any equivalent representation of the longitude.
    """
    field, column_values = _lon_only_field(sphere, rng)
    lat_obs = np.zeros_like(sphere.lon_degrees)

    for shift in (0.0, 360.0, -360.0):
        values = _interp(sphere, field, sphere.lon_degrees + shift, lat_obs)
        np.testing.assert_allclose(values, column_values, rtol=0, atol=1e-12)


def test_bilinear_interp_wraps_across_last_column(sphere, rng):
    """
    Points between the last grid column and 360 degrees are linearly
    interpolated between the last and first columns.
    """
    field, column_values = _lon_only_field(sphere, rng)
    dlon = sphere.lon_degrees[1] - sphere.lon_degrees[0]

    t = np.linspace(0, 1, 11)
    lon_obs = sphere.lon_degrees[-1] + t * dlon
    values = _interp(sphere, field, lon_obs, np.zeros_like(lon_obs))

    expected = (1 - t) * column_values[-1] + t * column_values[0]
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)


def test_bilinear_interp_longitude_conventions_agree(sphere, rng):
    """
    Longitudes in [-180, 0) give the same result as the equivalent
    longitudes in [180, 360).
    """
    field = rng.normal(size=sphere.grid_shape)
    lon_obs = rng.uniform(-180, 0, size=200)
    lat_obs = rng.uniform(-80, 80, size=200)

    np.testing.assert_allclose(
        _interp(sphere, field, lon_obs, lat_obs),
        _interp(sphere, field, lon_obs + 360, lat_obs),
        rtol=0,
        atol=1e-12,
    )


def test_bilinear_interp_exact_at_all_grid_nodes(sphere, rng):
    """
    Interpolating to any grid node reproduces the grid value, including
    at the irregularly spaced interior Gaussian latitudes.
    """
    field = rng.normal(size=sphere.grid_shape)
    ny, nx = sphere.grid_shape
    lon_obs = np.tile(sphere.lon_degrees, ny)
    lat_obs = np.repeat(sphere.lat_degrees, nx)

    values = _interp(sphere, field, lon_obs, lat_obs)
    np.testing.assert_allclose(values, field.ravel(), rtol=0, atol=1e-12)


def test_bilinear_interp_exact_for_field_linear_in_latitude(sphere, rng):
    """
    A field that is linear in latitude is reproduced exactly between
    grid rows, which requires the actual Gaussian latitudes to be used.
    """
    field = np.broadcast_to(sphere.lat_degrees[:, np.newaxis], sphere.grid_shape)
    lat_edge = sphere.lat_degrees[0]
    lon_obs = rng.uniform(0, 360, size=1000)
    lat_obs = rng.uniform(-lat_edge, lat_edge, size=1000)

    values = _interp(sphere, field, lon_obs, lat_obs)
    np.testing.assert_allclose(values, lat_obs, rtol=0, atol=1e-10)


def test_bilinear_interp_clamps_polar_caps(sphere, rng):
    """
    Points poleward of the outermost grid latitudes take the values of
    the outermost grid rows.
    """
    field = rng.normal(size=sphere.grid_shape)
    lon_obs = sphere.lon_degrees

    for row, pole in ((0, 90.0), (-1, -90.0)):
        lat_obs = np.full_like(lon_obs, pole)
        values = _interp(sphere, field, lon_obs, lat_obs)
        np.testing.assert_allclose(values, field[row], rtol=0, atol=1e-12)


def test_bilinear_interp_smooth_field_accuracy(sphere, rng):
    """
    Interpolating a smooth analytic field anywhere on the globe is
    accurate to within the expected bilinear interpolation error.
    """
    lon_grid, lat_grid = np.meshgrid(
        np.deg2rad(sphere.lon_degrees), np.deg2rad(sphere.lat_degrees)
    )

    def f(lon, lat):
        return np.cos(lat) * np.sin(lon) + 0.5 * np.sin(lat) * np.cos(2 * lon)

    lat_edge = sphere.lat_degrees[0]
    lon_obs = rng.uniform(-180, 360, size=2000)
    lat_obs = rng.uniform(-lat_edge, lat_edge, size=2000)

    values = _interp(sphere, f(lon_grid, lat_grid), lon_obs, lat_obs)
    expected = f(np.deg2rad(lon_obs), np.deg2rad(lat_obs))

    # Bilinear interpolation error is bounded by h**2 / 8 times the second
    # derivatives, where h is the grid spacing in radians. The second
    # derivatives of f are at most about 3, so h**2 is a safe bound.
    h = np.deg2rad(360 / sphere.grid_shape[1])
    tolerance = h**2
    assert np.max(np.abs(values - expected)) < tolerance


def test_nearest_grid_indices_matches_brute_force(sphere, rng):
    """
    The nearest grid indices agree with a brute force search for the
    closest grid latitude and (periodic) grid longitude.
    """
    n_obs = 5000
    lon_obs = rng.uniform(-360, 720, size=n_obs)
    lat_obs = rng.uniform(-90, 90, size=n_obs)

    j_idx, i_idx = nearest_grid_indices(
        lon_obs, lat_obs, sphere.lon_degrees, sphere.lat_degrees
    )

    lat_dist = np.abs(lat_obs[:, None] - sphere.lat_degrees[None, :])
    lon_dist = np.abs(
        (lon_obs[:, None] - sphere.lon_degrees[None, :] + 180) % 360 - 180
    )
    np.testing.assert_array_equal(j_idx, lat_dist.argmin(axis=1))
    np.testing.assert_array_equal(i_idx, lon_dist.argmin(axis=1))
