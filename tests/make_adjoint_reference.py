"""
Generate the reference data used by ``test_adjoint_matches_reference``.

Run from the repository root:

    python tests/make_adjoint_reference.py

The reference is the transpose of the tangent-linear model, with
respect to the unweighted coefficient product Re(sum(x * conj(y))),
applied to a fixed random spectral field. The transpose is a property of
the tangent-linear model alone, so the reference does not depend on the
inner product that the adjoint model is formulated with.

"""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from barotropic.adjoint import Model as AdjointModel
from barotropic.initialization import barotropic_decay, random_spectral_field
from barotropic.integration import run_adjoint, run_with_history
from barotropic.io import State
from barotropic.model import Model
from barotropic.transforms import Resolution, SpecType, Sphere

REFERENCE_FILE = Path(__file__).parent / "data" / "adjoint_reference.npz"

GRID_NUMBER = 16
TIME_STEP = timedelta(minutes=30)
RUN_TIME = timedelta(hours=6)
SEED = 20261103


def spectral_metric(sphere: Sphere) -> np.ndarray:
    """
    The weight the sphere's spectral inner product gives to each stored
    coefficient, found by probing it with unit vectors.

    """
    metric = np.empty(sphere.spec_shape, dtype=np.float64)
    for i in range(sphere.spec_shape[0]):
        e = np.zeros(sphere.spec_shape, dtype=np.complex128)
        e[i] = 1.0
        metric[i] = sphere.spectral_inner_product(e, e)
    return metric


def make_trajectory() -> tuple[Sphere, dict[datetime, State]]:
    """The sphere and nonlinear trajectory the reference is linearised about."""
    sphere = Sphere(Resolution.from_gaussian_grid_number(GRID_NUMBER))
    model = Model(sphere, TIME_STEP)
    model.initialize_grid(barotropic_decay(sphere))
    trajectory = run_with_history(model, RUN_TIME, TIME_STEP)
    return sphere, trajectory


def make_forcing(sphere: Sphere) -> SpecType:
    return random_spectral_field(sphere, np.random.default_rng(SEED), amplitude=1e-5)


def tangent_linear_transpose(
    sphere: Sphere, trajectory: dict[datetime, State], c: SpecType
) -> SpecType:
    """
    Apply the transpose of the tangent-linear model, with respect to the
    unweighted coefficient product, to c.

    The adjoint model ADJ is the adjoint with respect to the sphere's
    spectral inner product <x, y> = Re(sum(d * x * conj(y))) for some
    diagonal metric d. The transpose is then d * ADJ(c / d), whatever d
    is.

    """
    d = spectral_metric(sphere)
    adjoint_model = AdjointModel(sphere, trajectory, RUN_TIME, TIME_STEP)
    adjoint_model.initialize_spec(c / d)
    run_adjoint(adjoint_model, RUN_TIME)
    return d * adjoint_model.state.sens_spec


def main() -> None:
    sphere, trajectory = make_trajectory()
    forcing = make_forcing(sphere)
    transpose = tangent_linear_transpose(sphere, trajectory, forcing)
    REFERENCE_FILE.parent.mkdir(exist_ok=True)
    np.savez(REFERENCE_FILE, forcing=forcing, transpose=transpose)
    print(f"wrote {REFERENCE_FILE}")


if __name__ == "__main__":
    main()
