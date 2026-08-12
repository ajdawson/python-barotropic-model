from datetime import timedelta

import numpy as np

from barotropic.damping import SpectralDamping
from barotropic.initialization import random_spectral_field
from barotropic.transforms import Sphere, Resolution

from helpers import norm, report_inner_product_error


def test_damping_adjoint():
    resolution = Resolution.from_gaussian_grid_number(96)
    sphere = Sphere(resolution)
    damping = SpectralDamping(sphere)
    dt = timedelta(seconds=1200)

    # Generate random fields and tendencies.
    rng = np.random.default_rng(42)
    field_spec = random_spectral_field(sphere, rng, amplitude=3e-7)
    tendency_spec = random_spectral_field(sphere, rng, amplitude=3e-8)
    adjoint_output_spec = random_spectral_field(sphere, rng, amplitude=3e-8)

    # We are testing these products:
    #
    #     <D(x, y), z> == <x, D*_x(z)> + <y, D*_y(z)>
    #
    forward_tendency_spec = tendency_spec.copy()
    damping.apply(field_spec, forward_tendency_spec, dt)

    adj_field_spec = np.zeros_like(field_spec)
    adj_tendency_spec = adjoint_output_spec.copy()
    damping.apply_adjoint(adj_field_spec, adj_tendency_spec, dt)

    ip_left = sphere.spectral_inner_product(forward_tendency_spec, adjoint_output_spec)
    ip_right = sphere.spectral_inner_product(
        field_spec, adj_field_spec
    ) + sphere.spectral_inner_product(tendency_spec, adj_tendency_spec)

    ip = sphere.spectral_inner_product
    scale = max(
        norm(ip, forward_tendency_spec) * norm(ip, adjoint_output_spec),
        norm(ip, field_spec, tendency_spec)
        * norm(ip, adj_field_spec, adj_tendency_spec),
    )
    error = report_inner_product_error(
        ip_left, ip_right, scale, "<D(x, y), z>", "<(x, y), D*(z)>"
    )
    assert error < 1e-15
