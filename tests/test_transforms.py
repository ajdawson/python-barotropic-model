"""Tests for the spectral transforms, their adjoints and the real embedding."""

import numpy as np

from barotropic.initialization import random_spectral_field
from barotropic.transforms import Resolution, Sphere

from helpers import norm, report_inner_product_error


def _make_sphere():
    """Create a Sphere at T42 resolution for testing."""
    resolution = Resolution.from_gaussian_grid_number(32)
    return Sphere(resolution)


def test_spec_to_grid_adjoint():
    """
    Verify the adjoint of spec_to_grid:

        <spec_to_grid(x), f>_grid = <x, spec_to_grid_adjoint(f)>_spec

    where _grid and _spec are the sphere's grid and spectral inner
    products.
    """
    sphere = _make_sphere()
    rng = np.random.default_rng(42)

    x_spec = random_spectral_field(sphere, rng)
    f_grid = sphere.spec_to_grid(random_spectral_field(sphere, rng))

    s_x = sphere.spec_to_grid(x_spec)
    s_adj_f = sphere.spec_to_grid_adjoint(f_grid)
    ip_left = sphere.grid_inner_product(s_x, f_grid)
    ip_right = sphere.spectral_inner_product(x_spec, s_adj_f)
    scale = max(
        norm(sphere.grid_inner_product, s_x) * norm(sphere.grid_inner_product, f_grid),
        norm(sphere.spectral_inner_product, x_spec)
        * norm(sphere.spectral_inner_product, s_adj_f),
    )
    error = report_inner_product_error(
        ip_left, ip_right, scale, "<S(x), f>_g", "<x, S*(f)>_s"
    )
    assert error < 1e-15


def test_grid_to_spec_adjoint():
    """
    Verify the adjoint of grid_to_spec:

        <grid_to_spec(f), x>_spec = <f, grid_to_spec_adjoint(x)>_grid

    where _grid and _spec are the sphere's grid and spectral inner
    products.
    """
    sphere = _make_sphere()
    rng = np.random.default_rng(42)

    f_grid = sphere.spec_to_grid(random_spectral_field(sphere, rng))
    x_spec = random_spectral_field(sphere, rng)

    g_f = sphere.grid_to_spec(f_grid)
    g_adj_x = sphere.grid_to_spec_adjoint(x_spec)
    ip_left = sphere.spectral_inner_product(g_f, x_spec)
    ip_right = sphere.grid_inner_product(f_grid, g_adj_x)
    scale = max(
        norm(sphere.spectral_inner_product, g_f)
        * norm(sphere.spectral_inner_product, x_spec),
        norm(sphere.grid_inner_product, f_grid)
        * norm(sphere.grid_inner_product, g_adj_x),
    )
    error = report_inner_product_error(
        ip_left, ip_right, scale, "<G(f), x>_s", "<f, G*(x)>_g"
    )
    assert error < 1e-15


def test_uv_grid_to_vrtdiv_spec_adjoint():
    """
    Verify the adjoint of uv_grid_to_vrtdiv_spec:

        <uv_grid_to_vrtdiv_spec(u, v), (a, b)>_spec
            = <(u, v), uv_grid_to_vrtdiv_spec_adjoint(a, b)>_grid

    where the spectral inner product is the sum over both vorticity
    and divergence components, and the grid inner product is the sum
    over both u and v components.
    """
    sphere = _make_sphere()
    rng = np.random.default_rng(42)

    # Grid-space inputs
    u_grid = sphere.spec_to_grid(random_spectral_field(sphere, rng))
    v_grid = sphere.spec_to_grid(random_spectral_field(sphere, rng))

    # Spectral-space adjoint forcing
    a_spec = random_spectral_field(sphere, rng)
    b_spec = random_spectral_field(sphere, rng)

    # Forward
    vrt_spec, div_spec = sphere.uv_grid_to_vrtdiv_spec(u_grid, v_grid)

    # Adjoint
    adj_u, adj_v = sphere.uv_grid_to_vrtdiv_spec_adjoint(a_spec, b_spec)

    ip_left = sphere.spectral_inner_product(
        vrt_spec, a_spec
    ) + sphere.spectral_inner_product(div_spec, b_spec)
    ip_right = sphere.grid_inner_product(u_grid, adj_u) + sphere.grid_inner_product(
        v_grid, adj_v
    )

    scale = max(
        norm(sphere.spectral_inner_product, vrt_spec, div_spec)
        * norm(sphere.spectral_inner_product, a_spec, b_spec),
        norm(sphere.grid_inner_product, u_grid, v_grid)
        * norm(sphere.grid_inner_product, adj_u, adj_v),
    )
    error = report_inner_product_error(
        ip_left,
        ip_right,
        scale,
        "<VOD(u, v), (vo, d)>_s",
        "<(u, v), VOD*(vo, d)>_g",
    )

    assert error < 1e-15


def test_vrtdiv_spec_to_uv_grid_adjoint():
    """
    Verify the adjoint of vrtdiv_spec_to_uv_grid:

        <vrtdiv_spec_to_uv_grid(a, b), (u, v)>_grid
            = <(a, b), vrtdiv_spec_to_uv_grid_adjoint(u, v)>_spec

    where the grid inner product is the sum over both u and v
    components, and the spectral inner product is the sum over both
    vorticity and divergence components.
    """
    sphere = _make_sphere()
    rng = np.random.default_rng(42)

    # Spectral-space inputs
    a_spec = random_spectral_field(sphere, rng)
    b_spec = random_spectral_field(sphere, rng)

    # Grid-space adjoint forcing
    u_grid = sphere.spec_to_grid(random_spectral_field(sphere, rng))
    v_grid = sphere.spec_to_grid(random_spectral_field(sphere, rng))

    # Forward
    u_out, v_out = sphere.vrtdiv_spec_to_uv_grid(a_spec, b_spec)

    # Adjoint
    adj_a, adj_b = sphere.vrtdiv_spec_to_uv_grid_adjoint(u_grid, v_grid)

    ip_left = sphere.grid_inner_product(u_out, u_grid) + sphere.grid_inner_product(
        v_out, v_grid
    )
    ip_right = sphere.spectral_inner_product(
        a_spec, adj_a
    ) + sphere.spectral_inner_product(b_spec, adj_b)

    scale = max(
        norm(sphere.grid_inner_product, u_out, v_out)
        * norm(sphere.grid_inner_product, u_grid, v_grid),
        norm(sphere.spectral_inner_product, a_spec, b_spec)
        * norm(sphere.spectral_inner_product, adj_a, adj_b),
    )
    error = report_inner_product_error(
        ip_left,
        ip_right,
        scale,
        "<UV(vo, d), (u, v)>_g",
        "<(vo, d), UV*(u, v)>_s",
    )

    assert error < 1e-15


# ----------------------------------------------------------------------
# Normalisation of the transforms
#
# These tests pin down the properties of the SHTns transforms that the
# inner products and adjoints rely on. They state the weights explicitly
# rather than using the sphere's inner products, so that they hold
# whatever inner products the sphere declares.
# ----------------------------------------------------------------------


def _make_small_sphere():
    """Create a Sphere at T21 resolution for testing."""
    return Sphere(Resolution.from_gaussian_grid_number(16))


def _m_weight(sphere):
    """
    The weight of each stored spectral coefficient: 1 for m = 0 and 2
    for m > 0, since each stored m > 0 coefficient stands for both the
    +m and -m modes.

    """
    return np.where(sphere.m == 0, 1.0, 2.0)


def _spectral_norm(sphere, x):
    """The m-weighted norm of the spectral coefficients x."""
    return np.sqrt(np.sum(_m_weight(sphere) * np.abs(x) ** 2))


def _spherical_harmonics(sphere):
    """
    The complex spherical harmonics Y_lm (m >= 0) on the grid, with
    shape (nlm, nlat, nlon).

    Synthesis of a single coefficient c at (l, m) gives c * Y_lm for
    m = 0, and the sum of the +m and -m modes, 2 * Re(c * Y_lm), for
    m > 0. Synthesising c = 1 and c = 1j recovers the real and
    imaginary parts of Y_lm.

    """
    nlm = sphere.spec_shape[0]
    harmonics = np.empty((nlm,) + sphere.grid_shape, dtype=np.complex128)
    for i in range(nlm):
        e = np.zeros(sphere.spec_shape, dtype=np.complex128)
        e[i] = 1.0
        if sphere.m[i] == 0:
            harmonics[i] = sphere.spec_to_grid(e)
        else:
            harmonics[i] = 0.5 * (
                sphere.spec_to_grid(e) - 1j * sphere.spec_to_grid(1j * e)
            )
    return harmonics


def test_area_weights_sum_to_sphere_area():
    sphere = _make_small_sphere()
    assert abs(np.sum(sphere.area_weights) - 4 * np.pi) < 1e-13


def test_spherical_harmonics_are_orthonormal():
    """
    The area-weighted grid sums of Y_a * conj(Y_b) form the identity
    matrix, confirming the orthonormal normalisation used by SHTns and
    the meaning of the m_weight.

    """
    sphere = _make_small_sphere()
    harmonics = _spherical_harmonics(sphere).reshape(sphere.spec_shape[0], -1)
    weights = sphere.area_weights.ravel()
    gram = (harmonics * weights) @ np.conj(harmonics).T
    assert np.max(np.abs(gram - np.eye(sphere.spec_shape[0]))) < 1e-13


def test_parseval():
    """
    The area-weighted grid inner product of two synthesised fields is
    the m-weighted spectral inner product of their coefficients:

        sum(A * synth(x) * synth(y)) = Re(sum(w_m * x * conj(y)))

    """
    sphere = _make_small_sphere()
    rng = np.random.default_rng(42)
    x = random_spectral_field(sphere, rng)
    y = random_spectral_field(sphere, rng)

    grid = np.sum(sphere.area_weights * sphere.spec_to_grid(x) * sphere.spec_to_grid(y))
    spec = np.sum(_m_weight(sphere) * x * np.conj(y)).real

    scale = _spectral_norm(sphere, x) * _spectral_norm(sphere, y)
    error = report_inner_product_error(grid, spec, scale, "grid", "spectral")
    assert error < 1e-14


def test_analysis_is_quadrature_for_any_grid_field():
    """
    Analysis of any grid field, band-limited or not, is the Gaussian
    quadrature sum(A * conj(Y_lm) * g). This makes synthesis and
    analysis exact adjoints under the area-weighted grid and m-weighted
    spectral inner products.

    """
    sphere = _make_small_sphere()
    rng = np.random.default_rng(42)
    g = rng.standard_normal(sphere.grid_shape)

    harmonics = _spherical_harmonics(sphere)
    expected = np.sum(np.conj(harmonics) * sphere.area_weights * g, axis=(1, 2))

    actual = sphere.grid_to_spec(g)
    assert np.max(np.abs(actual - expected)) < 1e-13 * np.max(np.abs(expected))


def test_scalar_round_trip():
    sphere = _make_small_sphere()
    rng = np.random.default_rng(42)
    x = random_spectral_field(sphere, rng)
    x_round_trip = sphere.grid_to_spec(sphere.spec_to_grid(x))
    assert np.max(np.abs(x_round_trip - x)) < 1e-13 * np.max(np.abs(x))


def test_vector_round_trip():
    sphere = _make_small_sphere()
    rng = np.random.default_rng(42)
    # The l = 0 coefficients of vorticity and divergence have no wind.
    vrt = random_spectral_field(sphere, rng)
    div = random_spectral_field(sphere, rng)
    vrt[0] = div[0] = 0

    u, v = sphere.vrtdiv_spec_to_uv_grid(vrt, div)
    vrt_round_trip, div_round_trip = sphere.uv_grid_to_vrtdiv_spec(u, v)

    assert np.max(np.abs(vrt_round_trip - vrt)) < 1e-13 * np.max(np.abs(vrt))
    assert np.max(np.abs(div_round_trip - div)) < 1e-13 * np.max(np.abs(div))


def test_vector_energy():
    """
    The area-weighted integral of u^2 + v^2 is

        a^2 * sum(w_m * (|vrt|^2 + |div|^2) / (l(l+1)))

    over l > 0. This pins down the l(l+1) normalisation of the vector
    harmonics that appears in the vector transform adjoints.

    """
    sphere = _make_small_sphere()
    rng = np.random.default_rng(42)
    vrt = random_spectral_field(sphere, rng)
    div = random_spectral_field(sphere, rng)
    vrt[0] = div[0] = 0

    u, v = sphere.vrtdiv_spec_to_uv_grid(vrt, div)
    grid = np.sum(sphere.area_weights * (u**2 + v**2))

    l = sphere.l[1:].astype(np.float64)
    power = np.abs(vrt[1:]) ** 2 + np.abs(div[1:]) ** 2
    spec = sphere.radius**2 * np.sum(_m_weight(sphere)[1:] * power / (l * (l + 1)))

    # The energy is a norm, so it is its own scale.
    error = report_inner_product_error(grid, spec, spec, "grid", "spectral")
    assert error < 1e-14


def test_grid_inner_product_is_integral():
    """
    The grid inner product is the integral over the unit sphere, exact
    for band-limited fields.

    This is checked in two ways that don't depend on how the grid inner
    product is implemented:

    1. For synthesised fields it equals the m-weighted spectral inner
       product of their coefficients (Parseval).
    2. For sin(latitude), it gives the exact integral
       int sin^2(lat) dA = 4 pi / 3 over the unit sphere.

    """
    sphere = _make_small_sphere()
    rng = np.random.default_rng(42)
    x = random_spectral_field(sphere, rng)
    y = random_spectral_field(sphere, rng)

    grid = sphere.grid_inner_product(sphere.spec_to_grid(x), sphere.spec_to_grid(y))
    spec = np.sum(_m_weight(sphere) * x * np.conj(y)).real
    scale = _spectral_norm(sphere, x) * _spectral_norm(sphere, y)
    error = report_inner_product_error(grid, spec, scale, "<S(x), S(y)>_g", "spectral")
    assert error < 1e-14

    sin_lat = np.broadcast_to(np.sin(sphere.lat)[:, np.newaxis], sphere.grid_shape)
    integral = sphere.grid_inner_product(sin_lat, sin_lat)
    expected = 4 * np.pi / 3
    # The integral is a norm, so it is its own scale.
    error = report_inner_product_error(
        integral, expected, expected, "<sin(lat), sin(lat)>_g", "4 pi / 3"
    )
    assert error < 1e-14


def test_spectral_inner_product_is_physical():
    """
    The spectral inner product of two fields is the grid inner product
    of the synthesised fields, the integral over the unit sphere.

    """
    sphere = _make_small_sphere()
    rng = np.random.default_rng(42)
    x = random_spectral_field(sphere, rng)
    y = random_spectral_field(sphere, rng)

    expected = np.sum(
        sphere.area_weights * sphere.spec_to_grid(x) * sphere.spec_to_grid(y)
    )
    scale = _spectral_norm(sphere, x) * _spectral_norm(sphere, y)
    error = report_inner_product_error(
        sphere.spectral_inner_product(x, y),
        expected,
        scale,
        "<x, y>_s",
        "<S(x), S(y)>_g",
    )
    assert error < 1e-14


# ----------------------------------------------------------------------
# Real embedding of spectral fields
# ----------------------------------------------------------------------


def test_embedding_round_trips():
    sphere = _make_small_sphere()
    rng = np.random.default_rng(42)

    x = random_spectral_field(sphere, rng)
    np.testing.assert_allclose(
        sphere.extract_spec_from_real(sphere.embed_spec_in_real(x)), x, rtol=1e-14
    )

    z = rng.standard_normal(sphere.embed_spec_in_real(x).shape)
    np.testing.assert_allclose(
        sphere.embed_spec_in_real(sphere.extract_spec_from_real(z)), z, rtol=1e-14
    )


def test_embedding_preserves_inner_product():
    """
    The dot product of embedded fields is the sphere's spectral inner
    product, so the same embedding serves for both states and gradients
    passed to an external optimizer.

    """
    sphere = _make_small_sphere()
    rng = np.random.default_rng(42)
    x = random_spectral_field(sphere, rng)
    y = random_spectral_field(sphere, rng)

    embedded = np.dot(sphere.embed_spec_in_real(x), sphere.embed_spec_in_real(y))
    spectral = sphere.spectral_inner_product(x, y)

    scale = _spectral_norm(sphere, x) * _spectral_norm(sphere, y)
    error = report_inner_product_error(
        embedded, spectral, scale, "<E(x), E(y)>", "<x, y>_s"
    )
    assert error < 1e-15


def test_adjoint_outputs_are_real_at_m0():
    """
    The embedding drops the imaginary parts of the m = 0 coefficients,
    so adjoint transforms must produce exactly zero there for nothing to
    be lost when a gradient is embedded.

    """
    sphere = _make_small_sphere()
    rng = np.random.default_rng(42)
    f = rng.standard_normal(sphere.grid_shape)
    g = rng.standard_normal(sphere.grid_shape)

    outputs = (sphere.spec_to_grid_adjoint(f),) + sphere.vrtdiv_spec_to_uv_grid_adjoint(
        f, g
    )
    for adjoint_spec in outputs:
        assert np.all(adjoint_spec[sphere.m == 0].imag == 0)
        np.testing.assert_allclose(
            sphere.extract_spec_from_real(sphere.embed_spec_in_real(adjoint_spec)),
            adjoint_spec,
            rtol=1e-14,
        )
