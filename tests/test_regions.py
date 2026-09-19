"""Tests for the region masks."""

import numpy as np
import pytest

from barotropic.regions import box_mask, latitude_band_mask
from barotropic.transforms import Resolution, Sphere


def _make_sphere():
    """Create a Sphere at T42 resolution for testing."""
    resolution = Resolution.from_gaussian_grid_number(32)
    return Sphere(resolution)


def test_latitude_band_mask():
    """
    Verify the latitude band mask is 0 outside the band, 1 in the
    interior, and increases monotonically through each taper.
    """
    sphere = _make_sphere()
    lat_min, lat_max, taper_width = 30, 70, 10
    mask = latitude_band_mask(sphere, lat_min, lat_max, taper_width)
    lats = sphere.lat_degrees

    assert mask.shape == sphere.grid_shape
    assert np.all((mask >= 0) & (mask <= 1))
    # The mask does not vary with longitude.
    assert np.all(mask == mask[:, :1])

    profile = mask[:, 0]
    outside = (lats < lat_min) | (lats > lat_max)
    interior = (lats >= lat_min + taper_width) & (lats <= lat_max - taper_width)
    assert np.all(profile[outside] == 0)
    assert np.all(profile[interior] == 1)

    # Sort by latitude so the tapers can be checked for monotonicity,
    # whatever the ordering of the grid latitudes.
    order = np.argsort(lats)
    lats_sorted, profile_sorted = lats[order], profile[order]
    s_taper = (lats_sorted >= lat_min) & (lats_sorted < lat_min + taper_width)
    n_taper = (lats_sorted <= lat_max) & (lats_sorted > lat_max - taper_width)
    assert np.all(np.diff(profile_sorted[s_taper]) > 0)
    assert np.all(np.diff(profile_sorted[n_taper]) < 0)


@pytest.mark.parametrize(
    "lat_min, lat_max, taper_width",
    [(70, 30, 5), (30, 70, -1), (30, 40, 6)],
    ids=["reversed", "negative-taper", "overlapping-tapers"],
)
def test_latitude_band_mask_rejects_invalid(lat_min, lat_max, taper_width):
    """Invalid latitude limits or taper widths are rejected."""
    sphere = _make_sphere()
    with pytest.raises(ValueError):
        latitude_band_mask(sphere, lat_min, lat_max, taper_width)


def test_box_mask_hard_edges():
    """With no taper the box mask is 1 inside the box and 0 outside."""
    sphere = _make_sphere()
    lat_min, lat_max, lon_min, lon_max = 20.5, 60.5, 100.5, 200.5
    mask = box_mask(sphere, lat_min, lat_max, lon_min, lon_max, taper_width=0)
    lon2d, lat2d = np.meshgrid(sphere.lon_degrees, sphere.lat_degrees)
    inside = (
        (lat2d >= lat_min)
        & (lat2d <= lat_max)
        & (lon2d >= lon_min)
        & (lon2d <= lon_max)
    )
    np.testing.assert_array_equal(mask, np.where(inside, 1.0, 0.0))


def test_box_mask_tapered():
    """
    The tapered box mask is the product of tapered latitude and
    longitude profiles: 1 well inside the box, 0 outside, and between
    0 and 1 in the tapers.
    """
    sphere = _make_sphere()
    mask = box_mask(sphere, 20, 60, 100, 200, taper_width=10)
    lon2d, lat2d = np.meshgrid(sphere.lon_degrees, sphere.lat_degrees)
    outside = (lat2d < 20) | (lat2d > 60) | (lon2d < 100) | (lon2d > 200)
    interior = (lat2d >= 30) & (lat2d <= 50) & (lon2d >= 110) & (lon2d <= 190)
    assert np.all(mask[outside] == 0)
    assert np.all(mask[interior] == 1)
    taper = ~outside & ~interior
    assert np.all((mask[taper] >= 0) & (mask[taper] < 1))


def test_box_mask_crosses_zero_meridian():
    """
    A box with lon_min > lon_max crosses 0 degrees, and negative
    longitudes give the same box.
    """
    sphere = _make_sphere()
    mask = box_mask(sphere, 20, 60, 330, 30)
    np.testing.assert_array_equal(mask, box_mask(sphere, 20, 60, -30, 30))
    lons = sphere.lon_degrees
    j_lat = np.argmin(np.abs(sphere.lat_degrees - 40))
    assert mask[j_lat, np.argmin(np.abs(lons - 0))] == 1
    assert mask[j_lat, np.argmin(np.abs(lons - 350))] == 1
    assert mask[j_lat, np.argmin(np.abs(lons - 180))] == 0


@pytest.mark.parametrize(
    "lon_min, lon_max, taper_width",
    [(100, 100, 5), (100, 105, 5), (100, 200, -1)],
    ids=["no-width", "overlapping-tapers", "negative-taper"],
)
def test_box_mask_rejects_invalid(lon_min, lon_max, taper_width):
    """Invalid longitude limits or taper widths are rejected."""
    sphere = _make_sphere()
    with pytest.raises(ValueError):
        box_mask(sphere, 20, 60, lon_min, lon_max, taper_width)
