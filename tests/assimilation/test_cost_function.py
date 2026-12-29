"""Tests for the variational cost functions and their minimization."""

from datetime import datetime, timedelta
from itertools import pairwise

import numpy as np
import pytest
from scipy.optimize import check_grad

from barotropic.assimilation.cost_function import (
    AssimilationMonitor,
    CostFunction3DVar,
    CostFunction4DVar,
    VariationalCostFunction,
)
from barotropic.assimilation.cvt import (
    GridScaledCVT,
    background_error_amplitude,
    latitude_sigma,
)
from barotropic.assimilation.observations import Observation, Observations
from barotropic.initialization import random_spectral_field, zero_spectral_field
from barotropic.time import Window
from barotropic.transforms import Resolution, Sphere

START = datetime(2000, 1, 1, 0)
TIME_STEP = timedelta(minutes=30)


@pytest.fixture
def sphere():
    """Create a Sphere at T21 resolution for testing."""
    resolution = Resolution.from_gaussian_grid_number(16)
    return Sphere(resolution)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def cvt(sphere):
    return GridScaledCVT(
        sphere, background_error_amplitude(sphere), latitude_sigma(sphere)
    )


@pytest.fixture
def background(sphere, rng):
    return random_spectral_field(sphere, rng, amplitude=1e-5, truncation=10)


def _random_observations(
    n: int, rng: np.random.Generator, times: tuple[datetime, ...] = (START,)
) -> Observations:
    """Create a set of random u_wind/v_wind observation pairs."""
    observations = []
    for _ in range(n):
        lat = rng.uniform(low=-85, high=85)
        lon = rng.uniform(low=0, high=360)
        time = times[rng.integers(len(times))]
        for obs_type in ("u_wind", "v_wind"):
            observations.append(
                Observation(
                    time=time,
                    lat=lat,
                    lon=lon,
                    platform="FM-00 NULL",
                    obs_type=obs_type,
                    value=rng.normal(loc=0, scale=5.0),
                    sigma=2.5,
                )
            )
    return Observations(observations, sigma_trunc=2)


def _relative_gradient_error(
    cost_fn: VariationalCostFunction, sphere: Sphere, rng: np.random.Generator
) -> float:
    """Relative error of the gradient along a random direction."""
    n = sphere.embed_spec_in_real(zero_spectral_field(sphere)).size
    z = rng.standard_normal(n)

    def cost(z):
        return cost_fn.embedded_cost_and_grad(z)[0]

    def grad(z):
        return cost_fn.embedded_cost_and_grad(z)[1]

    # check_grad returns an absolute error, so scale it by the gradient.
    error = check_grad(cost, grad, z, direction="random", rng=rng)
    return error / np.linalg.norm(grad(z))


def test_gradient_3dvar(sphere, cvt, background, rng):
    """Verify the 3D-Var gradient against a finite difference."""
    obs = _random_observations(50, rng)
    cost_fn = CostFunction3DVar(sphere, cvt, obs, background)
    assert _relative_gradient_error(cost_fn, sphere, rng) < 1e-5


def test_gradient_4dvar(sphere, cvt, background, rng):
    """Verify the 4D-Var gradient against a finite difference."""
    window = Window(START, timedelta(hours=3))
    times = tuple(START + k * TIME_STEP for k in range(6))
    obs = _random_observations(50, rng, times)
    cost_fn = CostFunction4DVar(
        sphere,
        cvt,
        obs,
        background,
        TIME_STEP,
        window,
        obs.time_slots(window, TIME_STEP),
    )
    assert _relative_gradient_error(cost_fn, sphere, rng) < 1e-5


@pytest.mark.parametrize(
    "window, slot_length",
    [
        # Slots every 45 minutes fall between 30 minute model time steps.
        (Window(START, timedelta(hours=3)), timedelta(minutes=45)),
        # Slots built for a later window lie outside the analysis window.
        (Window(START + timedelta(hours=6), timedelta(hours=3)), TIME_STEP),
    ],
)
def test_4dvar_rejects_unusable_time_slots(
    sphere, cvt, background, rng, window, slot_length
):
    """Time slots that are not at model times in the window are rejected."""
    obs = _random_observations(10, rng)
    with pytest.raises(ValueError, match="time slot"):
        CostFunction4DVar(
            sphere,
            cvt,
            obs,
            background,
            TIME_STEP,
            Window(START, timedelta(hours=3)),
            obs.time_slots(window, slot_length),
        )


def _taylor_ratios(
    cost_fn: VariationalCostFunction, sphere: Sphere, rng: np.random.Generator
) -> np.ndarray:
    """
    The Taylor test ratios (J(z + a h) - J(z)) / (a * grad J(z) . h)
    for a = 1e-1, ..., 1e-8, in the real space seen by the optimizer.

    """
    n = sphere.embed_spec_in_real(zero_spectral_field(sphere)).size
    z = rng.standard_normal(n)
    h = rng.standard_normal(n)
    j, grad = cost_fn.embedded_cost_and_grad(z)
    slope = np.dot(grad, h)
    alphas = np.logspace(-1, -8, num=8)
    return np.array(
        [
            (cost_fn.embedded_cost_and_grad(z + a * h)[0] - j) / (a * slope)
            for a in alphas
        ]
    )


def _check_taylor_ratios(ratios: np.ndarray) -> None:
    """
    The ratios converge to 1, with the error falling by a factor of 10
    for each factor of 10 in the step, until rounding takes over.

    """
    errors = np.abs(ratios - 1)
    print()
    for k, (ratio, error) in enumerate(zip(ratios, errors)):
        print(f"a = 1e-{k + 1}    ratio = {ratio:.15f}    |ratio - 1| = {error:.2e}")
    for k in range(5):
        assert 5 < errors[k] / errors[k + 1] < 20
    assert np.min(errors) < 1e-5


def test_taylor_3dvar(sphere, cvt, background, rng):
    """Taylor test of the 3D-Var cost function and gradient."""
    obs = _random_observations(50, rng)
    cost_fn = CostFunction3DVar(sphere, cvt, obs, background)
    _check_taylor_ratios(_taylor_ratios(cost_fn, sphere, rng))


def test_taylor_4dvar(sphere, cvt, background, rng):
    """Taylor test of the 4D-Var cost function and gradient."""
    window = Window(START, timedelta(hours=3))
    times = tuple(START + k * TIME_STEP for k in range(6))
    obs = _random_observations(50, rng, times)
    cost_fn = CostFunction4DVar(
        sphere,
        cvt,
        obs,
        background,
        TIME_STEP,
        window,
        obs.time_slots(window, TIME_STEP),
    )
    _check_taylor_ratios(_taylor_ratios(cost_fn, sphere, rng))


def test_minimize_matches_observation_space_solution(sphere, cvt, background, rng):
    """
    Verify the 3D-Var minimum against the observation space solution:

        chi_a = G^T (G G^T + R)^-1 d

    where G = H U. This is cheap to compute directly for a small number
    of observations.
    """
    obs = _random_observations(10, rng)
    cost_fn = CostFunction3DVar(sphere, cvt, obs, background)

    # Build G one row at a time by applying its adjoint to unit vectors.
    p = len(cost_fn.innovation)
    G = np.array(
        [
            sphere.embed_spec_in_real(cvt.adjoint(cost_fn.obs_op.adjoint(e)))
            for e in np.eye(p)
        ]
    )
    R = np.diag(cost_fn.obs_error_variances)
    z_expected = G.T @ np.linalg.solve(G @ G.T + R, cost_fn.innovation)

    result = cost_fn.minimize()
    z = sphere.embed_spec_in_real(result.chi)
    assert np.linalg.norm(z - z_expected) / np.linalg.norm(z_expected) < 1e-4


def test_minimize_raises_when_not_converged(sphere, cvt, background, rng):
    """Minimization must fail loudly if it doesn't converge."""
    obs = _random_observations(100, rng)
    cost_fn = CostFunction3DVar(sphere, cvt, obs, background)
    with pytest.raises(RuntimeError):
        cost_fn.minimize(options={"maxiter": 2})


def test_monitor(sphere, cvt, background, rng):
    """
    The monitor is called for the starting point and every iteration,
    and its values are consistent with the minimization.
    """
    obs = _random_observations(50, rng)
    cost_fn = CostFunction3DVar(sphere, cvt, obs, background)
    history = []
    result = cost_fn.minimize(monitor=history.append)

    assert [info.iteration for info in history] == list(
        range(result.scipy_result.nit + 1)
    )
    first = history[0]
    assert first.gradient_norm_ratio == 1
    assert first.j_components["jb"] == 0
    assert first.j == pytest.approx(cost_fn.jo_bg)
    for previous, current in pairwise(history):
        assert current.j <= previous.j
    assert history[-1].j == result.j

    # The gradient matches a fresh evaluation at the same point.
    last = history[-1]
    _, gradient = cost_fn.cost_and_grad(last.chi)
    assert np.allclose(last.gradient, gradient)
    assert last.gradient_norm == pytest.approx(
        np.linalg.norm(sphere.embed_spec_in_real(gradient), ord=np.inf)
    )


def test_monitor_adds_no_evaluations(sphere, cvt, background, rng):
    """Monitoring reuses the minimizer's evaluations of the cost function."""
    obs = _random_observations(50, rng)
    cost_fn = CostFunction3DVar(sphere, cvt, obs, background)
    original = cost_fn.embedded_cost_and_grad
    evaluations = 0

    def counting_cost_and_grad(z):
        nonlocal evaluations
        evaluations += 1
        return original(z)

    cost_fn.embedded_cost_and_grad = counting_cost_and_grad
    result = cost_fn.minimize(monitor=lambda info: None)
    assert evaluations == result.scipy_result.nfev


def test_assimilation_monitor_prints(sphere, cvt, background, rng, capsys):
    """The printing monitor reports the starting point as iteration 0."""
    obs = _random_observations(10, rng)
    cost_fn = CostFunction3DVar(sphere, cvt, obs, background)
    result = cost_fn.minimize(monitor=AssimilationMonitor())
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == result.scipy_result.nit + 1
    assert lines[0].startswith("  Iteration  0:")
