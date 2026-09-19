"""
Calculation of singular vectors of TL propagator.

The purpose of this module is to demonstrate roughly how one might
compute initial condition perturbations for an ensemble, making use of
the tangent linear and adjoint models to calculate SV perturbations.

"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional, Protocol

import numpy as np
from scipy.sparse.linalg import eigsh, LinearOperator

from barotropic.adjoint import Model as AdjointModel
from barotropic.initialization import zero_spectral_field
from barotropic.integration import run, run_adjoint, run_with_history
from barotropic.io import State, PerturbationState
from barotropic.model import Model
from barotropic.tangent_linear import Model as TLModel
from barotropic.time import Window
from barotropic.transforms import SpecType, Sphere


class Svs:
    """
    Singular vectors of the tangent linear propagator.

    The singular vectors are the initial perturbations that grow most
    over the optimization window, with growth measured as the ratio of
    the size of the evolved perturbation in the final time norm to the
    size of the initial perturbation in the initial time norm.

    The tangent linear and adjoint models are linearized about a
    nonlinear model trajectory, which is run from ``initial_condition``
    over the optimization window when the object is created. The
    nonlinear, tangent linear and adjoint models all use the same time
    step and model settings, so the tangent linear and adjoint models
    are the linearization of the trajectory model. The trajectory is
    available as the ``trajectory`` attribute.

    Arguments
    ---------

    sphere
        The `Sphere` describing the model geometry.

    initial_condition
        The spectral vorticity at the start of the optimization window,
        from which the nonlinear trajectory is run.

    optimization_window
        The time window over which perturbation growth is optimized. Its
        length must be a whole number of time steps.

    time_step
        The time step of the nonlinear, tangent linear and adjoint
        models.

    initial_time_norm
        The norm D used to measure the initial perturbation, which must
        be diagonal.

    final_time_norm
        The norm C used to measure the evolved perturbation, which may
        be localized.

    """

    def __init__(
        self,
        sphere: Sphere,
        initial_condition: SpecType,
        optimization_window: Window,
        time_step: timedelta,
        initial_time_norm: DiagonalNorm,
        final_time_norm: Norm,
    ):
        length = optimization_window.length
        if length <= timedelta(0) or length % time_step:
            raise ValueError(
                f"optimization window length {length} is not a positive "
                f"multiple of the time step {time_step}"
            )
        self.sphere = sphere
        self.optimization_window = optimization_window
        self.dt = time_step
        self.initial_norm = initial_time_norm
        self.final_norm = final_time_norm
        self.trajectory = self.run_trajectory(initial_condition)

    def run_trajectory(self, initial_condition: SpecType) -> dict[datetime, State]:
        """
        Run the nonlinear trajectory over the optimization window.

        The state is saved at every time step, because the tangent
        linear and adjoint models need the linearization state at each
        of their steps.

        """
        model = Model(
            self.sphere,
            self.dt,
            reference_datetime=self.optimization_window.start,
        )
        model.initialize_spec(initial_condition)
        return run_with_history(model, self.optimization_window.length, self.dt)

    def operator(self, x: SpecType) -> SpecType:
        """
        The operator to compute the eigenvalues/eigenvectors of.

        This function defines the application of our chosen operator to
        an arbitrary vector in norm-transformed space (spectral vorticity
        scaled by the square root of the initial time norm). We will give
        this function to a Lanczos-type algorithm to determine some of
        the leading eigenvectors.

        This operator acting on a vector x is defined as

            D^{-1/2} M^T C M D^{-1/2} x

        where

            - D is the initial time norm weighting (diagonal)
            - C is the final time norm operator, which may be localized
            - M is the forward tangent linear model
            - M^T is the adjoint of the tangent linear model

        """
        # M D^{-1/2}:
        #     Start by applying the forward model to the norm space initial
        #     vector
        x_t = self.forward_model(self.initial_norm.inverse_half(x))

        # C:
        #     Apply the final time norm operator, which includes any
        #     localization to a region of interest.
        y_t = self.final_norm.forward(x_t)

        # D^{-1/2} M^T:
        #     Run the adjoint model initialised with the previously calculated
        #     final time norm weighted vector, and apply the remaining portion
        #     of the initial time norm weighting.
        return self.initial_norm.inverse_half(self.adjoint_model(y_t))

    def forward_model(self, x: SpecType) -> SpecType:
        """
        The M operator.

        Runs the tangent linear model forward over the optimization
        window from a given initial perturbation vector. Applied to an initial
        time singular vector this gives the evolved singular vector,
        whose size in the final time norm is its singular value.

        """
        tl = TLModel(
            self.sphere,
            self.trajectory,
            self.dt,
            reference_datetime=self.optimization_window.start,
        )
        tl.initialize_spec(x)
        run(tl, self.optimization_window.length)
        return tl.state.dvrt_spec

    def adjoint_model(self, x: SpecType) -> SpecType:
        """
        The M^T operator.

        Runs the adjoint model backward from a given initial forcing.

        """
        adj = AdjointModel(
            self.sphere,
            self.trajectory,
            self.optimization_window.length,
            self.dt,
            reference_datetime=self.optimization_window.start,
        )
        adj.initialize_spec(x)
        run_adjoint(adj, self.optimization_window.length)
        return adj.state.sens_spec

    def embedded_operator(self, z: np.ndarray) -> np.ndarray:
        """
        Apply the operator, but in a real-embedding space.

        This is suitable for passing to an eigensolver that expects to
        work with real vectors. The embedding is required, not just a
        convenience: the operator is linear over the reals but not over
        the complex numbers, because multiplying a field's spectral
        coefficients by i makes its m = 0 coefficients imaginary, which
        is not a valid real field.

        """
        x = self.sphere.extract_spec_from_real(z)
        y = self.operator(x)
        return self.sphere.embed_spec_in_real(y)

    def solve(
        self,
        num_svs: int,
        rng: Optional[np.random.Generator] = None,
        tol: float = 1e-3,
        ncv: Optional[int] = None,
        maxiter: Optional[int] = None,
    ) -> SVResult:
        """
        Find the leading singular vectors.

        The singular vectors are found as the eigenvectors with the
        largest eigenvalues of the symmetric operator defined by
        `operator`, using the Lanczos solver `scipy.sparse.linalg.eigsh`.
        Each application of the operator costs one tangent linear and one
        adjoint model run, so the solver settings control the cost.

        Arguments
        ---------

        num_svs
            The number of singular vectors to find.

        rng
            A NumPy random number generator used to choose the solver's
            starting vector. A new default generator is used if not given.

        tol
            Relative accuracy of the eigenvalues, passed to `eigsh`. The
            `eigsh` default of 0 (machine precision) needs many more
            operator applications for little benefit in the singular
            vectors, so a looser default of 1e-3 is used.

            Note that `eigsh` is a single-vector Lanczos method, which
            finds only one vector from each repeated eigenvalue's
            eigenspace until rounding errors build up enough to reveal
            the others. With a loose tolerance it usually stops before
            then, so if the trajectory has an exact symmetry (giving
            repeated singular values) some singular vectors will be
            missing from the result. Real flows have no exact
            symmetries, so this mostly affects idealized test cases.

        ncv
            The number of Lanczos vectors, passed to `eigsh`. Must be
            greater than ``num_svs``. If not given, the `eigsh` default
            of ``max(2 * num_svs + 1, 20)`` is used.

        maxiter
            The maximum number of solver restarts, passed to `eigsh`.

        Raises
        ------
        scipy.sparse.linalg.ArpackNoConvergence
            If the solver does not converge within ``maxiter`` restarts.

        """
        # The solver works with real vectors but our operator is defined
        # on complex spectral vorticity coefficients. We embed the complex
        # vector in real space and define a wrapped operator that extracts
        # the embedded real vector into complex space, applies the operator
        # and embeds the result in real space. The solver only ever sees
        # real vectors, the operator only sees complex vectors.
        #
        # The starting vector is chosen at random in the real embedding,
        # its scale does not matter.
        if rng is None:
            rng = np.random.default_rng()
        n = self.sphere.embed_spec_in_real(zero_spectral_field(self.sphere)).size
        v0 = rng.standard_normal(n)

        # Define a linear operator that applies our (real embedded) operator
        # All we need to do is provide the shape of the operator and a function
        # that applies it to a vector, along with the type of values it uses.
        operator_applications = 0

        def monitored_operator(z):
            nonlocal operator_applications
            operator_applications += 1
            return self.embedded_operator(z)

        shape = (v0.size, v0.size)
        op = LinearOperator(shape, matvec=monitored_operator, dtype=np.float64)

        # Now solve for the leading k eigenvalues and eigenvectors of our
        # operator. The operator is positive semi-definite, so the largest
        # algebraic eigenvalues are the ones we want.
        w, v_embedded = eigsh(
            op, k=num_svs, which="LA", v0=v0, tol=tol, ncv=ncv, maxiter=maxiter
        )

        # The order of the returned eigenpairs is not guaranteed, so sort
        # them to put the largest eigenvalue first. The eigenvectors are
        # returned as columns, which we extract from the real embedding
        # into rows of spectral vorticity.
        order = np.argsort(w)[::-1]
        w = w[order]
        v = np.array(
            [self.sphere.extract_spec_from_real(col) for col in v_embedded[:, order].T]
        )

        # Singular values are the square root of the eigenvalues we've solved
        # for. Eigenvalues near zero can come out slightly negative because
        # of rounding, so clip them first.
        singular_values = np.sqrt(np.clip(w, 0.0, None))

        # The initial time singular vectors are the eigenvectors, but we need
        # to undo the norm weighting so that the SVs are in physical space.
        initial_svs = self.initial_norm.inverse_half(v)

        return SVResult(
            sphere=self.sphere,
            optimization_window=self.optimization_window,
            singular_values=singular_values,
            initial_svs=initial_svs,
            initial_norm=self.initial_norm,
            operator_applications=operator_applications,
        )


class SVResult:
    """
    The result of calculating singular vectors.

    This object contains the singular values and the initial time
    singular vectors. It also contains the sphere describing the
    geometry of the singular vectors, the optimization window, and the
    initial time norm. The singular vectors are valid at the start of
    the optimization window.

    The initial time singular vectors are stored as physical fields
    (spectral vorticity), x_k = D^{-1/2} v_k, where v_k are the unit
    length eigenvectors found by the solver in the norm-transformed
    space and D is the initial time norm. The initial time norm is a
    way of measuring a physical field, ``||x||_D = sqrt(<x, D x>)``, and
    for the singular vectors

        <x_i, D x_j> = <v_i, v_j> = 1 if i == j, otherwise 0

    so each physical singular vector has size 1 in the initial time
    norm, and they are orthogonal to each other in that norm.

    To see how a singular vector grows, evolve it with the tangent
    linear model, for example with `Svs.forward_model`. The evolved
    singular vectors M x_k satisfy

        <M x_i, C M x_j> = sigma_i^2 if i == j, otherwise 0

    in the final time norm C, so they are orthogonal in that norm and
    the size of each is its singular value.

    The perturbation methods (`sv_perturbation`, `sampled_perturbation`
    and `random_perturbation`) all take an ``amplitude``, which is the
    size of the perturbation measured in the initial time norm. Norms
    scale linearly, ``||a x||_D = |a| ||x||_D``, so multiplying a
    physical singular vector by ``amplitude`` gives a physical
    perturbation whose size in the initial time norm is ``amplitude``,
    no transform between spaces is needed. Any
    other field can be measured the same way with
    ``norm_of(result.initial_norm, x)``, for example to choose an
    amplitude as a fraction of the size of the control state.

    """

    def __init__(
        self,
        sphere: Sphere,
        optimization_window: Window,
        singular_values: np.ndarray,
        initial_svs: np.ndarray,
        initial_norm: DiagonalNorm,
        operator_applications: int,
    ):
        self.sphere = sphere
        self.optimization_window = optimization_window
        self.num_svs = len(singular_values)
        self.operator_applications = operator_applications
        self.singular_values = singular_values
        #: Spectral vorticity of the initial time singular vectors, one per row.
        self.initial_svs_spec = initial_svs
        self.initial_norm = initial_norm

    @property
    def initial_svs(self) -> list[PerturbationState]:
        """The initial time singular vectors, each of unit size."""
        return [
            PerturbationState.from_spec(self.sphere, self.initial_svs_spec[i])
            for i in range(self.num_svs)
        ]

    def sv_perturbation(self, k: int, amplitude: float) -> PerturbationState:
        """
        A perturbation shaped like a single initial time singular vector.

        The singular vectors have unit size in the initial time norm, so
        the perturbation is ``amplitude * x_k`` and its size in the
        initial time norm is exactly ``amplitude``.

        Arguments
        ---------

        k
            The index of the singular vector, 0 for the leading one.

        amplitude
            The size of the perturbation in the initial time norm.

        """
        return PerturbationState.from_spec(
            self.sphere, amplitude * self.initial_svs_spec[k]
        )

    def sampled_perturbation(
        self, rng: np.random.Generator, amplitude: float
    ) -> PerturbationState:
        """
        A random Gaussian combination of the initial time singular vectors.

        The perturbation is

            x = (amplitude / sqrt(K)) * sum_k (c_k * x_k)

        where K is the number of singular vectors, x_k are the initial
        time singular vectors and c_k are independent draws from a
        standard normal distribution. Because the singular vectors are
        orthonormal in the initial time norm the cross terms vanish, and

            ||x||_D^2 = (amplitude^2 / K) * sum_k c_k^2

        whose expected value is ``amplitude^2``. So the RMS size of x in
        the initial time norm, over many draws, is ``amplitude`` whatever
        the value of K. The size of an individual draw varies around it.

        Arguments
        ---------

        rng
            A NumPy random number generator used to draw the coefficients.

        amplitude
            The RMS size of the perturbation in the initial time norm.

        """
        coeffs = rng.standard_normal(self.num_svs)
        pert_spec = (coeffs[:, np.newaxis] * self.initial_svs_spec).sum(axis=0)
        pert_spec *= amplitude / np.sqrt(self.num_svs)
        return PerturbationState.from_spec(self.sphere, pert_spec)

    def random_perturbation(
        self, rng: np.random.Generator, amplitude: float
    ) -> PerturbationState:
        """
        A perturbation in a random direction, for comparison with the
        singular vectors.

        The direction is drawn uniformly in the space of the initial
        time norm, i.e., with no preference for any direction as
        measured by the norm the singular vectors are defined in. The
        perturbation is scaled so that its size in the initial time norm
        is exactly ``amplitude``, the same as `sv_perturbation`.

        Note that with the energy norm a direction that is uniform in
        energy has most of its vorticity at small scales.

        Arguments
        ---------

        rng
            A NumPy random number generator used to draw the direction.

        amplitude
            The size of the perturbation in the initial time norm.

        """
        # A standard normal draw in the real embedding is white noise with
        # respect to the spectral inner product, so it is isotropic in the
        # norm-transformed space, and D^{-1/2} maps it back to spectral
        # vorticity. A global mean (l = 0) vorticity perturbation is not
        # physical, so it is removed.
        n = self.sphere.embed_spec_in_real(zero_spectral_field(self.sphere)).size
        z = self.sphere.extract_spec_from_real(rng.standard_normal(n))
        z[self.sphere.l == 0] = 0
        pert_spec = self.initial_norm.inverse_half(z)
        pert_spec *= amplitude / norm_of(self.initial_norm, pert_spec)
        return PerturbationState.from_spec(self.sphere, pert_spec)


def norm_of(norm: Norm, x: SpecType) -> float:
    """
    The size of a spectral vorticity field measured in a given norm.

    This is ``sqrt(<x, norm.forward(x)>)``, using the spectral inner
    product of the norm's sphere. It works with any norm, including
    localized ones.

    """
    return float(np.sqrt(norm.sphere.spectral_inner_product(x, norm.forward(x))))


class Norm(Protocol):
    """
    A protocol describing classes that implement norms usable at the
    final time in the singular vector computation.

    The norm is a symmetric positive semi-definite operator C, such
    that ``<x, forward(x)>``, using the spectral inner product of the
    norm's ``sphere``, is the squared norm of x. It need not be
    diagonal, which allows it to include localization to a region of
    interest.

    """

    #: The sphere whose spectral inner product the norm is defined with.
    sphere: Sphere

    def forward(self, x: SpecType) -> SpecType:
        """Apply the full norm to a vector."""
        ...


class DiagonalNorm(Norm, Protocol):
    """
    A protocol describing classes that implement diagonal norms, usable
    at either the initial or final time in the singular vector
    computation.

    The norm is applied with the sphere's spectral inner product, which
    is already the integral over the sphere, so the diagonal holds only
    the physical weighting of each spectral coefficient.

    """

    def inverse_half(self, x: SpecType) -> SpecType:
        """Apply the inverse square root of the norm to a vector."""
        ...


class EnstrophyNorm:
    """
    An enstrophy norm in spectral space.

    For a spectral vorticity field x, ``<x, forward(x)>`` is the
    integral of squared vorticity over the unit sphere, equal to
    ``sum(sphere.area_weights * vrt_grid**2)``. This is the sphere's
    spectral inner product itself, so the norm is the identity.

    The area weights sum to 4*pi, so ``sqrt(<x, forward(x)>) / sqrt(4*pi)``
    is the global RMS vorticity.

    """

    def __init__(self, sphere: Sphere):
        self.sphere = sphere

    def forward(self, x: SpecType) -> SpecType:
        return x.copy()

    def inverse_half(self, x: SpecType) -> SpecType:
        return x.copy()


class EnergyNorm:
    """
    A kinetic energy norm in spectral space.

    For a spectral vorticity field x, ``<x, forward(x)>`` is the
    integral of squared wind speed over the unit sphere, equal to
    ``sum(sphere.area_weights * (u_grid**2 + v_grid**2))``, which is
    twice the kinetic energy per unit mass. The weighting is minus the
    inverse Laplacian, a^2 / (l(l+1)).

    The area weights sum to 4*pi, so ``sqrt(<x, forward(x)>) / sqrt(4*pi)``
    is the global RMS wind speed.

    The global mean (l = 0) carries no energy, so the inverse square
    root is set to zero there rather than being infinite.

    """

    def __init__(self, sphere: Sphere):
        self.sphere = sphere
        self.weight = np.maximum(-sphere.inverse_laplacian.real, 0.0)
        self.weight_inv_half = np.zeros_like(self.weight)
        self.weight_inv_half[sphere.l > 0] = 1.0 / np.sqrt(self.weight[sphere.l > 0])

    def forward(self, x: SpecType) -> SpecType:
        return self.weight * x

    def inverse_half(self, x: SpecType) -> SpecType:
        return self.weight_inv_half * x


def _check_mask(sphere: Sphere, mask: np.ndarray) -> np.ndarray:
    if mask.shape != sphere.grid_shape:
        raise ValueError(
            f"mask shape {mask.shape} does not match the grid shape {sphere.grid_shape}"
        )
    return mask


class LocalEnstrophyNorm:
    """
    An enstrophy norm localized by a grid-space mask.

    For a spectral vorticity field x, ``<x, forward(x)>`` is the
    mask-weighted integral of squared vorticity over the unit sphere,
    equal to ``sum(sphere.area_weights * mask * vrt_grid**2)``. The mask
    weights the enstrophy density, it is not applied to the vorticity
    before squaring. With a mask of ones this is the same as
    `EnstrophyNorm`. Suitable masks can be made with the functions in
    `barotropic.regions`.

    This norm is not diagonal, so it can only be used at the final time.

    """

    def __init__(self, sphere: Sphere, mask: np.ndarray):
        self.sphere = sphere
        self.weight = _check_mask(sphere, mask)

    def forward(self, x: SpecType) -> SpecType:
        vrt_grid = self.sphere.spec_to_grid(x)
        return self.sphere.spec_to_grid_adjoint(self.weight * vrt_grid)


class LocalEnergyNorm:
    """
    A kinetic energy norm localized by a grid-space mask.

    For a spectral vorticity field x, ``<x, forward(x)>`` is the
    mask-weighted integral of squared wind speed over the unit sphere,
    equal to ``sum(sphere.area_weights * mask * (u_grid**2 + v_grid**2))``.
    The mask weights the energy density, it is not applied to the winds
    before squaring. With a mask of ones this is the same as `EnergyNorm`.
    Suitable masks can be made with the functions in `barotropic.regions`.

    The energy is computed from the winds in grid space, so the norm
    measures the energy inside the masked region. Masking the vorticity
    and computing energy from that does not, because the streamfunction
    of the masked vorticity is not confined to the region.

    This norm is not diagonal, so it can only be used at the final time.

    """

    def __init__(self, sphere: Sphere, mask: np.ndarray):
        self.sphere = sphere
        self.weight = _check_mask(sphere, mask)

    def forward(self, x: SpecType) -> SpecType:
        u_grid, v_grid = self.sphere.vrtdiv_spec_to_uv_grid(x, np.zeros_like(x))
        vrt_spec, _ = self.sphere.vrtdiv_spec_to_uv_grid_adjoint(
            self.weight * u_grid, self.weight * v_grid
        )
        return vrt_spec
