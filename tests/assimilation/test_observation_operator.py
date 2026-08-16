"""Tests for the observation operator."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from barotropic.assimilation.observation_operator import (
    BilinearInterpolator,
    ObservationOperator,
)
from barotropic.assimilation.observations import Observation, Observations, TimeSlot
from barotropic.initialization import random_spectral_field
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


def _random_observations(n: int, rng: np.random.Generator) -> Observations:
    """Create a set of random u_wind/v_wind observation pairs."""
    observations = []
    for _ in range(n):
        lat = rng.uniform(low=-85, high=85)
        lon = rng.uniform(low=0, high=360)
        for obs_type in ("u_wind", "v_wind"):
            observations.append(
                Observation(
                    time=datetime(2000, 1, 1, 0),
                    lat=lat,
                    lon=lon,
                    platform="FM-00 NULL",
                    obs_type=obs_type,
                    value=rng.normal(loc=0, scale=5.0),
                    sigma=2.5,
                )
            )
    return Observations(observations, sigma_trunc=2)


def test_observation_operator_adjoint(sphere, rng):
    """
    Verify the adjoint of the observation operator:

        <H dx, y>_obs = <dx, H^T y>_spec

    where _obs is the Euclidean inner product in observation space
    and _spec is the sphere's spectral inner product.
    """
    obs = _random_observations(50, rng)
    obs_op = ObservationOperator(sphere, obs)

    dx = random_spectral_field(sphere, rng)
    y = rng.normal(size=len(obs))

    h_dx = obs_op.forward(dx)
    ht_y = obs_op.adjoint(y)
    lhs = np.dot(h_dx, y)
    rhs = sphere.spectral_inner_product(dx, ht_y)
    scale = max(
        norm(np.dot, h_dx) * norm(np.dot, y),
        norm(sphere.spectral_inner_product, dx)
        * norm(sphere.spectral_inner_product, ht_y),
    )

    error = report_inner_product_error(
        lhs, rhs, scale, "<H dx, y>_obs", "<dx, H^T y>_spec"
    )

    assert error < 1e-15


def test_interpolator_adjoint(sphere, rng):
    """
    Verify the adjoint of the interpolator:

        <I f, y>_obs = <f, I^T y>_grid

    where _obs is the Euclidean inner product in observation space and
    _grid is the sphere's area-weighted grid inner product.
    """
    obs = _random_observations(50, rng)
    interpolator = BilinearInterpolator.for_observations(sphere, obs)

    f = rng.standard_normal(sphere.grid_shape)
    y = rng.normal(size=len(obs))

    i_f = interpolator.forward(f)
    it_y = interpolator.adjoint(y)
    lhs = np.dot(i_f, y)
    rhs = sphere.grid_inner_product(f, it_y)
    scale = max(
        norm(np.dot, i_f) * norm(np.dot, y),
        norm(sphere.grid_inner_product, f) * norm(sphere.grid_inner_product, it_y),
    )

    error = report_inner_product_error(
        lhs, rhs, scale, "<I f, y>_obs", "<f, I^T y>_grid"
    )

    assert error < 1e-15


def _observation(obs_type: str, lat: float = 10.0, lon: float = 20.0) -> Observation:
    return Observation(
        time=datetime(2000, 1, 1, 0),
        lat=lat,
        lon=lon,
        platform="FM-00 NULL",
        obs_type=obs_type,
        value=1.0,
        sigma=2.5,
    )


def test_observation_operator_rejects_unhandled_obs_types(sphere):
    """Observation types that no component handles are an error."""
    obs = Observations(
        [_observation("u_wind"), _observation("v_wind"), _observation("height")],
        sigma_trunc=2,
    )
    with pytest.raises(ValueError, match="height"):
        ObservationOperator(sphere, obs)


def test_observation_operator_requires_both_wind_components(sphere):
    """Wind observations must include both the u and v components."""
    obs = Observations([_observation("u_wind")], sigma_trunc=2)
    with pytest.raises(ValueError, match="v_wind"):
        ObservationOperator(sphere, obs)


def test_interpolator_subset_matches_full(sphere, rng):
    """
    An interpolator restricted to a subset of the observation locations
    gives the same results as the full interpolator at those locations.
    """
    obs = _random_observations(50, rng)
    interp = BilinearInterpolator.for_observations(sphere, obs)
    mask = np.sort(rng.choice(len(obs), size=30, replace=False))
    sub = interp.subset(mask)

    grid_field = rng.normal(size=sphere.grid_shape)
    np.testing.assert_array_equal(
        sub.forward(grid_field), interp.forward(grid_field)[mask]
    )

    y = rng.normal(size=len(mask))
    y_full = np.zeros(len(obs))
    y_full[mask] = y
    np.testing.assert_allclose(
        sub.adjoint(y), interp.adjoint(y_full), rtol=0, atol=1e-14
    )


def test_observation_operator_slots_match_full(sphere, rng):
    """
    Applying the operator slot by slot gives the same results as
    applying it to all observations at once, including on repeated
    calls that reuse the cached per-slot interpolators.
    """
    start = datetime(2000, 1, 1, 0)
    observations = []
    for hour in (0, 6, 12):
        for _ in range(20):
            lat = rng.uniform(low=-85, high=85)
            lon = rng.uniform(low=0, high=360)
            for obs_type in ("u_wind", "v_wind"):
                observations.append(
                    Observation(
                        time=start + timedelta(hours=hour),
                        lat=lat,
                        lon=lon,
                        platform="FM-00 NULL",
                        obs_type=obs_type,
                        value=rng.normal(loc=0, scale=5.0),
                        sigma=2.5,
                    )
                )
    obs = Observations(observations, sigma_trunc=2)
    obs_op = ObservationOperator(sphere, obs)
    slots = [
        TimeSlot.build(
            start + timedelta(hours=hour - 3), start + timedelta(hours=hour + 3), obs
        )
        for hour in (0, 6, 12)
    ]

    dx = random_spectral_field(sphere, rng)
    y = rng.normal(size=len(obs))
    full_forward = obs_op.forward(dx)

    adjoint_sum = np.zeros_like(obs_op.adjoint(y))
    for slot in slots:
        for _ in range(2):
            np.testing.assert_array_equal(
                obs_op.forward(dx, slot), full_forward[slot.mask]
            )
        adjoint_sum += obs_op.adjoint(y[slot.mask], slot)

    full_adjoint = obs_op.adjoint(y)
    np.testing.assert_allclose(
        adjoint_sum, full_adjoint, rtol=0, atol=1e-12 * np.max(np.abs(full_adjoint))
    )
