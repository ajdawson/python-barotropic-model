"""Tests for observation thinning and superobbing."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from barotropic.assimilation.observations import Observation, Observations
from barotropic.time import Window
from barotropic.transforms import Resolution, Sphere


@pytest.fixture
def sphere():
    """Create a Sphere at T42 resolution for testing."""
    resolution = Resolution.from_gaussian_grid_number(32)
    return Sphere(resolution)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def _ob(time, lat, lon, value=1.0, sigma=2.0, obs_type="u_wind") -> Observation:
    return Observation(
        time=time,
        lat=lat,
        lon=lon,
        platform="FM-00 NULL",
        obs_type=obs_type,
        value=value,
        sigma=sigma,
    )


T0 = datetime(2000, 1, 1, 0)


@pytest.mark.parametrize("method", ["thin", "superob"])
def test_latest_time_retained(sphere, method):
    """Observations at the latest time are not dropped without timeslots."""
    obs = Observations(
        [_ob(T0, 45.0, 100.0), _ob(T0 + timedelta(hours=1), -45.0, 200.0)],
        sigma_trunc=2,
    )
    reduced = getattr(obs, method)(sphere)
    assert len(reduced) == 2


def test_superob_wraps_longitude(sphere):
    """Obs either side of 0/360 are grouped together and averaged sensibly."""
    lat = sphere.lat_degrees[10]
    obs = Observations(
        [_ob(T0, lat, 359.5, value=1.0), _ob(T0, lat, 0.5, value=3.0)],
        sigma_trunc=2,
    )
    superobs = obs.superob(sphere)
    assert len(superobs) == 1
    lon = superobs.lons[0]
    assert min(lon, 360 - lon) < 1e-9
    assert superobs.values[0] == pytest.approx(2.0)


def test_thin_wraps_longitude(sphere):
    """Thinning picks the ob nearest the 0 degree grid point across the wrap."""
    lat = sphere.lat_degrees[10]
    obs = Observations(
        [_ob(T0, lat, 359.8, value=1.0), _ob(T0, lat, 1.0, value=2.0)],
        sigma_trunc=2,
    )
    thinned = obs.thin(sphere)
    assert len(thinned) == 1
    assert thinned.values[0] == 1.0


def test_grouping_matches_brute_force(sphere, rng):
    """Each ob is grouped with the nearest grid latitude and longitude."""
    n = 500
    lats = rng.uniform(-89.9, 89.9, n)
    lons = rng.uniform(0, 360, n)
    obs = Observations(
        [
            _ob(T0, lat, lon, value=float(i))
            for i, (lat, lon) in enumerate(zip(lats, lons))
        ],
        sigma_trunc=2,
    )

    def lon_distance(a, b):
        d = np.abs(a - b) % 360
        return np.minimum(d, 360 - d)

    groups = obs._obs_groups(sphere, None)
    assert sum(len(g) for (*_, g) in groups) == n
    for _slot, _obs_type, lat_idx, lon_idx, group in groups:
        for o in group:
            assert lat_idx == np.abs(sphere.lat_degrees - o.lat).argmin()
            assert lon_idx == lon_distance(sphere.lon_degrees, o.lon).argmin()


def test_superob_equal_sigma(sphere):
    """With equal errors a superob is the plain mean, with sigma / sqrt(N)."""
    lat, lon = sphere.lat_degrees[20], sphere.lon_degrees[30]
    values = [1.0, 2.0, 6.0]
    obs = Observations(
        [_ob(T0, lat + 0.1 * k, lon, value=v, sigma=3.0) for k, v in enumerate(values)],
        sigma_trunc=0,
    )
    superobs = obs.superob(sphere)
    assert len(superobs) == 1
    assert superobs.values[0] == pytest.approx(np.mean(values))
    assert superobs.error_variances[0] == pytest.approx(3.0**2 / len(values))


@pytest.mark.parametrize("method", ["thin", "superob"])
def test_time_slot_counts_preserved(sphere, rng, method):
    """Reduced obs fall back into the time slots they were reduced within."""
    window = Window(T0, timedelta(hours=6))
    slot_length = timedelta(hours=1)

    n = 400
    seconds = rng.uniform(0, window.length.total_seconds(), n)
    # A small region so that many obs share grid cells.
    lats = rng.uniform(40, 50, n)
    lons = rng.uniform(355, 365, n) % 360
    obs = Observations(
        [
            _ob(window.start + timedelta(seconds=float(s)), lat, lon)
            for s, lat, lon in zip(seconds, lats, lons)
        ],
        sigma_trunc=2,
    )

    slots = obs.time_slots(window, slot_length)
    reduced = getattr(obs, method)(sphere, timeslots=list(slots.values()))
    reduced_slots = reduced.time_slots(window, slot_length)

    groups = obs._obs_groups(sphere, list(slots.values()))
    expected = {
        t: sum(1 for (s, *_) in groups if s is slot) for t, slot in slots.items()
    }
    assert {t: s.num_obs for t, s in reduced_slots.items()} == expected
    assert len(reduced) < n


def test_time_slots_edges():
    """Slots are centred on the valid times, with half-width edge slots."""
    window = Window(T0, timedelta(hours=12))
    slot_length = timedelta(hours=1)
    obs = Observations([_ob(T0, 0.0, 0.0)], sigma_trunc=2)
    slots = obs.time_slots(window, slot_length)

    valid_times = list(slots)
    assert valid_times == [T0 + k * slot_length for k in range(13)]

    first, last = slots[window.start], slots[window.end]
    assert (first.start, first.end) == (window.start, window.start + slot_length / 2)
    assert (last.start, last.end) == (window.end - slot_length / 2, window.end)

    interior = slots[T0 + 5 * slot_length]
    assert interior.end - interior.start == slot_length
    assert interior.midpoint == T0 + 5 * slot_length


def test_time_slots_partition_consecutive_windows(rng):
    """Every ob in two consecutive windows falls in exactly one slot."""
    slot_length = timedelta(hours=1)
    window_1 = Window(T0, timedelta(hours=12))
    window_2 = Window(window_1.end, timedelta(hours=12))

    # Include obs exactly on the window boundaries and on slot boundaries.
    seconds = list(rng.uniform(0, 24 * 3600, 500)) + [
        0,
        1800,
        12 * 3600,
        12 * 3600 - 1800,
    ]
    obs = Observations(
        [_ob(T0 + timedelta(seconds=float(s)), 0.0, 0.0) for s in seconds],
        sigma_trunc=2,
    )

    masks = [
        slot.mask
        for window in (window_1, window_2)
        for slot in obs.time_slots(window, slot_length).values()
    ]
    counts = np.bincount(np.concatenate(masks), minlength=len(obs))
    assert np.all(counts == 1)


def test_time_slots_incompatible_length():
    obs = Observations([_ob(T0, 0.0, 0.0)], sigma_trunc=2)
    with pytest.raises(ValueError):
        obs.time_slots(Window(T0, timedelta(hours=12)), timedelta(hours=5))
