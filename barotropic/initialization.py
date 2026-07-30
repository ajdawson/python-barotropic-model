"""Tools to help with generating initial states."""

from typing import Optional

import numpy as np

from barotropic.transforms import GridType, SpecType, Sphere


def barotropic_decay(
    sphere: Sphere,
    A: float = 8e-5,
    m: int = 4,
    eddy_lat: float = 45,
    eddy_width: float = 15,
) -> GridType:
    """
    Construct an initial state consisting of a zonal flow with an
    imposed vorticity perturbation.

    With default values, this condition matches the default initial
    condition used in the GFDL idealized spectral barotropic model.

    Arguments
    ---------

    sphere : barotropic.transforms.Sphere
        A spectral transforms object to handle transforms between grid
        and spectral space.

    A : float, optional
        Amplitude of the perturbation.

    m : int, optional
        Wavenumber of the perturbation (number of waves around a circle
        of latitude).

    eddy_lat : float, optional
        The latitude at which the perturbation is centred, in degrees.

    eddy_width : float, optional
        The width of the perturbation in degrees of latitude.

    Returns
    -------

    numpy.ndarray
        A gridpoint vorticity field.

    References
    ----------

    Held, I. M. (1985) Pseudomomentum and the orthogonality of modes in
        shear flows. J. Atmos. Sci., 42, 2280-2288.
        https://doi.org/10.1175/1520-0469(1985)042%3C2280:PATOOM%3E2.0.CO;2

    Held, I. M. and Phillips, P. J. (1986) Linear and Nonlinear
        barotropic decay on the Sphere. J. Atmos. Sci., 44, 200-207.
        https://doi.org/10.1175/1520-0469(1987)044<0200:LANBDO>2.0.CO;2

    GFDL Idealized Spectral Models Quickstart:
        https://www.gfdl.noaa.gov/idealized-spectral-models-quickstart/.

    """
    lon, lat = np.meshgrid(sphere.lon, sphere.lat)
    cos_lat = np.cos(lat)
    sin_lat = np.sin(lat)

    u_grid = 25 * cos_lat - 30 * cos_lat**3 + 300 * sin_lat**2 * cos_lat**6
    v_grid = np.zeros_like(u_grid)
    yy = (np.rad2deg(lat) - eddy_lat) / eddy_width
    vrt_perturbation = 0.5 * A * cos_lat * np.exp(-yy * yy) * np.cos(m * lon)

    vrt_spec, _ = sphere.uv_grid_to_vrtdiv_spec(u_grid, v_grid)
    vrt_mean = sphere.spec_to_grid(vrt_spec)
    vrt_grid = vrt_mean + vrt_perturbation

    return vrt_grid


def from_vrt_grid(
    sphere: Sphere, vrt_grid: GridType
) -> tuple[SpecType, GridType, GridType, GridType]:
    """
    Derive a self-consistent initial state from vorticity in grid space.

    Arguments
    ---------

    sphere
        A spectral transforms object to handle transforms between grid
        and spectral space.

    vrt_grid
        A 2d array containing vorticity values. The array's dimensions
        must be compatible with the geometry of ``sphere``.

    Returns
    -------

    (vrt_spec, vrt_grid, u_grid, v_grid)
        A 4-tuple of the model state.

    """
    vrt_spec = sphere.grid_to_spec(vrt_grid)
    vrt_grid = sphere.spec_to_grid(vrt_spec)
    u_grid, v_grid = sphere.vrtdiv_spec_to_uv_grid(vrt_spec, np.zeros_like(vrt_spec))
    return vrt_spec, vrt_grid, u_grid, v_grid


def from_vrt_spec(
    sphere: Sphere, vrt_spec: SpecType
) -> tuple[SpecType, GridType, GridType, GridType]:
    """
    Derive a self-consistent initial state from vorticity in spectral space.

    Arguments
    ---------

    sphere
        A spectral transforms object to handle transforms between grid
        and spectral space.

    vrt_spec
        An array of spectral coefficients of vorticity, compatible with
        ``sphere``.

    Returns
    -------

    (vrt_spec, vrt_grid, u_grid, v_grid)
        A 4-tuple of the model state.

    """
    vrt_grid = sphere.spec_to_grid(vrt_spec)
    u_grid, v_grid = sphere.vrtdiv_spec_to_uv_grid(vrt_spec, np.zeros_like(vrt_spec))
    return vrt_spec, vrt_grid, u_grid, v_grid


def random_spectral_field(
    sphere: Sphere,
    rng: np.random.Generator,
    amplitude: float = 1.0,
    truncation: Optional[int] = None,
) -> SpecType:
    """
    Generate a random spectral field with the correct structure for
    a given sphere.

    The returned field ensures m = 0 coefficients are real. Optionally,
    the field can be truncated to a maximum spherical harmonic degree to
    control the spectral bandwidth.

    Every stored coefficient is given the same variance, which makes
    this a generic random field, suitable for example as a direction in
    a dot-product test or as a perturbation. It is *not* white noise
    with respect to the sphere's spectral inner product, which counts
    each m > 0 coefficient twice because it stands for both the +m and
    -m modes, so the m > 0 coefficients of white noise have half the
    variance of the m = 0 ones. To draw white noise, for example a
    control variable with unit covariance, draw a standard normal
    vector in the real embedding and extract it:

        n = sphere.embed_spec_in_real(zero_spectral_field(sphere)).size
        chi = sphere.extract_spec_from_real(rng.standard_normal(n))

    Arguments
    ---------

    sphere
        The model's `Sphere` instance defining the spectral space.

    rng
        A NumPy random number generator instance (e.g., created by
        `numpy.random.default_rng`).

    amplitude
        The magnitude of the generated coefficients. Each random
        coefficient is drawn from a standard normal distribution
        and then multiplied by this value.

    truncation
        If given, spectral coefficients beyond this truncation are
        set to zero. For example, ``truncation=20`` produces a T20
        field. This is useful for ensuring that quadratic products
        with other fields remain band-limited on the transform grid.

    Returns
    -------

    numpy.ndarray
        A complex spectral coefficient array.

    """
    field = (
        rng.standard_normal(sphere.spec_shape)
        + 1j * rng.standard_normal(sphere.spec_shape)
    ) * amplitude
    field[sphere.m == 0] = field[sphere.m == 0].real
    if truncation is not None:
        field[sphere.l > truncation] = 0
    return field


def zero_spectral_field(sphere: Sphere):
    """
    Generate a zero spectral field with the correct structure for a
    given sphere.

    Arguments
    ---------

    sphere
        The model's `Sphere` instance defining the spectral space.

    """
    return np.zeros(sphere.spec_shape, dtype=np.complex128)
