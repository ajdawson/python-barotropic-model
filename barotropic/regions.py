"""Grid masks for selecting regions of the sphere."""

import numpy as np

from barotropic.transforms import Sphere


def _taper_profile(
    x: np.ndarray, lower: float, upper: float, taper_width: float
) -> np.ndarray:
    """
    A 1D profile that is 1 between ``lower`` and ``upper`` and 0 outside,
    with a raised cosine taper of width ``taper_width`` inside each end.
    """
    if not lower < upper:
        raise ValueError(f"the lower limit {lower} must be less than {upper}")
    if taper_width < 0:
        raise ValueError(f"the taper width {taper_width} must not be negative")
    if 2 * taper_width > upper - lower:
        raise ValueError(
            f"the tapers of width {taper_width} overlap in a region of "
            f"width {upper - lower}"
        )
    inside = (x >= lower) & (x <= upper)
    profile = np.where(inside, 1.0, 0.0)
    if taper_width > 0:
        distance = np.minimum(x - lower, upper - x)
        tapered = inside & (distance < taper_width)
        profile[tapered] = 0.5 * (1 - np.cos(np.pi * distance[tapered] / taper_width))
    return profile


def latitude_band_mask(
    sphere: Sphere, lat_min: float, lat_max: float, taper_width: float = 5
) -> np.ndarray:
    """
    A grid mask selecting a given latitude band.

    The mask is 1 inside the given latitude band and 0 outside. There is
    an optional (and recommended) tapering option to smoothly blend
    between retained and masked values to avoid sharp discontinuities,
    which can be deactivated by selecting a taper width of 0. The tapers
    are inside the band, so the band must be at least twice as wide as
    the taper.

    Arguments
    ---------

    sphere
        The `Sphere` describing the grid.

    lat_min, lat_max
        The southern and northern edges of the band, in degrees.

    taper_width
        The width of the taper at each edge, in degrees of latitude.

    Raises
    ------
    ValueError
        If ``lat_min`` is not less than ``lat_max``, the taper width is
        negative, or the tapers would overlap.

    """
    profile = _taper_profile(sphere.lat_degrees, lat_min, lat_max, taper_width)
    return np.broadcast_to(profile[:, np.newaxis], sphere.grid_shape).copy()


def box_mask(
    sphere: Sphere,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    taper_width: float = 5,
) -> np.ndarray:
    """
    A grid mask selecting a latitude-longitude box.

    The mask is 1 inside the box and 0 outside, with a raised cosine
    taper inside each edge, as in `latitude_band_mask`. It is the
    product of a latitude profile and a longitude profile. A taper width
    of 0 gives hard edges.

    Longitudes are cyclic, the box extends eastward from ``lon_min`` to
    ``lon_max``. If ``lon_min`` is greater than ``lon_max`` the box
    crosses the 0 degree meridian, so for example ``lon_min=330,
    lon_max=30`` and ``lon_min=-30, lon_max=30`` both select the same
    60 degree wide box.

    Arguments
    ---------

    sphere
        The `Sphere` describing the grid.

    lat_min, lat_max
        The southern and northern edges of the box, in degrees.

    lon_min, lon_max
        The western and eastern edges of the box, in degrees.

    taper_width
        The width of the taper at each edge, in degrees of latitude for
        the southern and northern edges and degrees of longitude for the
        western and eastern edges. A degree of longitude is shorter than
        a degree of latitude away from the equator, so the western and
        eastern tapers are narrower in distance.

    Raises
    ------
    ValueError
        If ``lat_min`` is not less than ``lat_max``, the box has no
        width in longitude, the taper width is negative, or the tapers
        would overlap. For a box covering all longitudes, use
        `latitude_band_mask`.

    """
    lat_profile = _taper_profile(sphere.lat_degrees, lat_min, lat_max, taper_width)
    # Measure longitude eastward from the western edge, so the box always
    # runs from 0 to its width whether or not it crosses 0 degrees.
    lon_width = (lon_max - lon_min) % 360
    if lon_width == 0:
        raise ValueError(
            f"the box from longitude {lon_min} to {lon_max} has no width, "
            "use latitude_band_mask for a band covering all longitudes"
        )
    lon_offset = (sphere.lon_degrees - lon_min) % 360
    lon_profile = _taper_profile(lon_offset, 0, lon_width, taper_width)
    return lat_profile[:, np.newaxis] * lon_profile[np.newaxis, :]
