"""Test for the tangent linear model using the Taylor test."""

from datetime import timedelta

import numpy as np

from barotropic.initialization import barotropic_decay, random_spectral_field
from barotropic.integration import run, run_with_history
from barotropic.model import Model
from barotropic.tangent_linear import Model as TLModel
from barotropic.transforms import Resolution, Sphere


def test_tangent_linear_taylor_test():
    """
    Verify the tangent linear model using the Taylor test.

    For a perturbation scaled by λ, the ratio

        R = ||NL(IC + λδ) - NL(IC)|| / ||TL(λδ)||

    should satisfy R - 1 = O(λ) as λ → 0, until floating-point
    cancellation noise dominates at very small λ.

    The test checks that:
      1. At λ=1e-6, R is close to 1
      2. The convergence rate is first-order (each decade
         in λ gains roughly one digit in R) for λ from 1e-1 to 1e-4
    """
    resolution = Resolution.from_gaussian_grid_number(64)
    sphere = Sphere(resolution)
    time_step = timedelta(seconds=1200)
    run_time = timedelta(hours=12)

    # Run unperturbed trajectory
    traj_model = Model(sphere, time_step)
    initial_condition = sphere.grid_to_spec(barotropic_decay(sphere))
    traj_model.initialize_spec(initial_condition)
    trajectory = run_with_history(traj_model, run_time)
    traj_final = traj_model.state.vrt_spec

    # Random perturbation
    rng = np.random.default_rng(42)
    initial_perturbation = random_spectral_field(sphere, rng, amplitude=3e-8)

    # Run Taylor test over a range of λ values
    lambdas = np.logspace(0, -6, num=7)
    ratios = []

    print()
    for lm in lambdas:
        perturbation = lm * initial_perturbation

        nl = Model(sphere, time_step)
        nl.initialize_spec(initial_condition + perturbation)
        run(nl, run_time)

        tl = TLModel(sphere, trajectory, time_step)
        tl.initialize_spec(perturbation)
        run(tl, run_time)

        nl_norm = sphere.spectral_norm(nl.state.vrt_spec - traj_final)
        tl_norm = sphere.spectral_norm(tl.state.dvrt_spec)
        ratio = nl_norm / tl_norm
        ratios.append(ratio)
        print(f"λ = {lm:8.2e}    R = {ratio:21.19e}")

    # Check 1: At λ=1e-6, the ratio should be very close to 1.
    # R - 1 is O(λ), and extrapolating from larger λ the linearization
    # error is about 1e-10 here. The cancellation error is O(ε_mach/λ),
    # also about 1e-10, so R should agree with 1 to about 9 digits.
    r_at_1e6 = ratios[6]  # λ = 1e-6
    assert abs(r_at_1e6 - 1) < 1e-9, (
        f"Taylor test: ratio at λ=1e-6 is {r_at_1e6}, expected ~1"
    )

    # Check 2: Verify first-order convergence — each factor of 10
    # reduction in λ should reduce |R-1| by roughly a factor of 10.
    # Check this over the range λ=1e-1 to λ=1e-4. Cancellation noise is
    # already significant at λ=1e-5, where it is comparable to the
    # linearization error, so convergence is not checked beyond 1e-4.
    # At λ=1 the higher order terms can be as large as the first order
    # one, depending on the norm used, so convergence is not checked
    # from there.
    for i in range(1, 4):
        error_large = abs(ratios[i] - 1)
        error_small = abs(ratios[i + 1] - 1)
        convergence_rate = error_large / error_small
        print(
            f"λ = {lambdas[i]:8.2e} → {lambdas[i + 1]:8.2e}    "
            f"convergence rate = {convergence_rate:.1f}"
        )
        assert convergence_rate > 5, (
            f"Taylor test: convergence rate between λ={lambdas[i]:.0e} "
            f"and λ={lambdas[i + 1]:.0e} is {convergence_rate:.1f}, expected ~10"
        )
