"""Adjoint correctness test using the inner product identity."""

from datetime import datetime, timedelta

import numpy as np

from barotropic.initialization import (
    barotropic_decay,
    from_vrt_spec,
    random_spectral_field,
)
from barotropic.integration import (
    run,
    run_adjoint,
    run_adjoint_with_history,
    run_with_history,
)
from barotropic.model import Model
from barotropic.tangent_linear import Model as TLModel
from barotropic.adjoint import Model as AdjointModel
from barotropic.transforms import Resolution, Sphere

from helpers import norm, report_inner_product_error
from make_adjoint_reference import (
    REFERENCE_FILE,
    RUN_TIME,
    TIME_STEP,
    make_forcing,
    make_trajectory,
    tangent_linear_transpose,
)


def test_adjoint_inner_product():
    """
    Verify the adjoint using the inner product test:

        <TL(x), y> = <x, ADJ(y)>

    where TL is the tangent-linear model, ADJ is its adjoint, and
    the inner product is the sphere's spectral inner product.
    """
    resolution = Resolution.from_gaussian_grid_number(96)
    sphere = Sphere(resolution)
    time_step = 1200
    run_time = 12 * 3600

    # Run nonlinear model to generate trajectory
    nl_model = Model(sphere, time_step)
    nl_model.initialize_grid(barotropic_decay(sphere))
    trajectory = run_with_history(nl_model, run_time, time_step)

    # Generate random perturbations in spectral space, truncated to
    # l <= 20.
    rng = np.random.default_rng(42)
    pert_ntrunc = 20
    x_spec = random_spectral_field(sphere, rng, amplitude=3e-8, truncation=pert_ntrunc)
    y_spec = random_spectral_field(sphere, rng, amplitude=3e-8, truncation=pert_ntrunc)

    # Run TL model forward with perturbation x
    tl_model = TLModel(sphere, trajectory, time_step)
    tl_model.initialize_spec(x_spec)
    run(tl_model, run_time)
    tlx_spec = tl_model.state.dvrt_spec

    # Run adjoint model backward with forcing y
    adj_model = AdjointModel(sphere, trajectory, run_time, time_step)
    adj_model.initialize_spec(y_spec)
    run_adjoint(adj_model, run_time)
    adjy_spec = adj_model.state.sens_spec

    # Inner product test: <TL(x), y> should equal <x, ADJ(y)>
    ip = sphere.spectral_inner_product
    ip_left = ip(tlx_spec, y_spec)
    ip_right = ip(x_spec, adjy_spec)
    scale = max(
        norm(ip, tlx_spec) * norm(ip, y_spec), norm(ip, x_spec) * norm(ip, adjy_spec)
    )
    error = report_inner_product_error(
        ip_left, ip_right, scale, "<TL(x), y>", "<x, ADJ(y)>"
    )

    assert error < 1e-15, f"Adjoint test failed: scaled error {error} exceeds tolerance"


def test_adjoint_state_at_intermediate_time():
    """
    Verify the adjoint state at an intermediate time of the backward
    integration using the inner product test:

        <TL_k(x), y> = <x, ADJ_k(y)>

    where TL_k propagates a perturbation x added to the tangent-linear
    state at an intermediate time t_k to the end of the run, and
    ADJ_k(y) is the adjoint state at t_k recorded by
    `run_adjoint_with_history`.
    """
    sphere, trajectory = make_trajectory()
    intermediate_time = RUN_TIME // 2
    rng = np.random.default_rng(7)
    x_spec = random_spectral_field(sphere, rng, amplitude=1e-5)
    y_spec = random_spectral_field(sphere, rng, amplitude=1e-5)

    # Run the TL model from a zero perturbation to the intermediate time,
    # then perturb the current state and its derived grid fields, and run
    # on to the end.
    tl_model = TLModel(sphere, trajectory, TIME_STEP)
    tl_model.initialize_spec(np.zeros(sphere.spec_shape, dtype=np.complex128))
    run(tl_model, intermediate_time)
    (
        tl_model.dvrt_spec[tl_model.step_controller.current],
        tl_model.dvrt_grid[:],
        tl_model.du_grid[:],
        tl_model.dv_grid[:],
    ) = from_vrt_spec(sphere, x_spec)
    run(tl_model, RUN_TIME)
    tlx_spec = tl_model.state.dvrt_spec

    # Run the adjoint model backward over the whole run, keeping the
    # adjoint state at every time step.
    adj_model = AdjointModel(sphere, trajectory, RUN_TIME, TIME_STEP)
    adj_model.initialize_spec(y_spec)
    history = run_adjoint_with_history(adj_model, RUN_TIME, TIME_STEP)
    intermediate_datetime = datetime(1, 1, 1) + timedelta(seconds=intermediate_time)
    adjy_spec = history[intermediate_datetime].sens_spec

    ip = sphere.spectral_inner_product
    ip_left = ip(tlx_spec, y_spec)
    ip_right = ip(x_spec, adjy_spec)
    scale = max(
        norm(ip, tlx_spec) * norm(ip, y_spec), norm(ip, x_spec) * norm(ip, adjy_spec)
    )
    error = report_inner_product_error(
        ip_left, ip_right, scale, "<TL_k(x), y>", "<x, ADJ_k(y)>"
    )
    assert error < 1e-15


def test_adjoint_matches_reference():
    """
    Verify the adjoint model against stored reference data.

    The reference is the transpose of the tangent-linear model with
    respect to the unweighted coefficient product, which doesn't depend
    on the inner product the adjoint is formulated with. See
    make_adjoint_reference.py for how it is computed and regenerated.

    The transpose is also checked directly against the tangent-linear
    model, so a stale reference can't pass unnoticed.
    """
    reference = np.load(REFERENCE_FILE)
    sphere, trajectory = make_trajectory()

    forcing = reference["forcing"]
    np.testing.assert_array_equal(forcing, make_forcing(sphere))
    transpose = tangent_linear_transpose(sphere, trajectory, forcing)

    error = np.linalg.norm(transpose - reference["transpose"])
    assert error < 1e-12 * np.linalg.norm(reference["transpose"])

    # The adjoint output must be real at m = 0 for the real embedding.
    assert np.all(transpose[sphere.m == 0].imag == 0)

    # <TL(x), c> = <x, TL^T(c)> in the unweighted coefficient product.
    x = random_spectral_field(sphere, np.random.default_rng(1), amplitude=1e-5)
    tl_model = TLModel(sphere, trajectory, TIME_STEP)
    tl_model.initialize_spec(x)
    run(tl_model, RUN_TIME)
    tlx = tl_model.state.dvrt_spec
    ip_left = np.sum(tlx * np.conj(forcing)).real
    ip_right = np.sum(x * np.conj(transpose)).real
    scale = max(
        np.linalg.norm(tlx) * np.linalg.norm(forcing),
        np.linalg.norm(x) * np.linalg.norm(transpose),
    )
    error = report_inner_product_error(
        ip_left, ip_right, scale, "<TL(x), c>", "<x, TL^T(c)>"
    )
    assert error < 1e-15
