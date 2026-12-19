from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, override

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from barotropic.adjoint import Model as AdjointModel
from barotropic.assimilation.cvt import ControlVariableTransform
from barotropic.assimilation.observation_operator import ObservationOperator
from barotropic.assimilation.observations import Observations, TimeSlot
from barotropic.initialization import zero_spectral_field
from barotropic.integration import run_adjoint_with_snapshots, run_with_snapshots
from barotropic.io import PerturbationState, State
from barotropic.model import Model
from barotropic.tangent_linear import Model as TLModel
from barotropic.time import Window
from barotropic.transforms import SpecType, Sphere


@dataclass
class MinimizationResult:
    """Result of a variational minimization."""

    #: The minimized state variable chi
    chi: SpecType
    #: The full increment in physical space
    increment: PerturbationState
    #: The total cost function value after minimization
    j: float
    #: Breakdown of components that contribute to the cost function
    j_components: dict[str, float]
    #: The result from scipy.optimize.minimize
    scipy_result: OptimizeResult


@dataclass
class IterationInfo:
    """The state of a variational minimization at one iteration."""

    #: The iteration number, 0 is the starting point of the minimization
    iteration: int
    #: The control variable chi at this iteration
    chi: SpecType
    #: The gradient of the cost function with respect to chi
    gradient: SpecType
    #: The total cost function value
    j: float
    #: Breakdown of components that contribute to the cost function
    j_components: dict[str, float]
    #: The infinity norm of the gradient, its largest component
    gradient_norm: float
    #: The gradient norm relative to its value at iteration 0
    gradient_norm_ratio: float


class AssimilationMonitor:
    """
    Prints diagnostics for each iteration of a minimization. Pass an
    instance as the `monitor` argument of
    `VariationalCostFunction.minimize`.

    """

    def __call__(self, info: IterationInfo) -> None:
        print(
            f"  Iteration {info.iteration:2d}: "
            f"J = {info.j:11.6f}, "
            f"Jb = {info.j_components['jb']:11.6f}, "
            f"Jo = {info.j_components['jo']:11.6f}, "
            f"||∇J||∞ = {info.gradient_norm:11.6e}, "
            f"||∇J||∞ / ||∇J₀||∞ = {info.gradient_norm_ratio:11.6e}"
        )


class _MonitoredMinimization:
    """
    Connects a monitor to the minimization of a cost function without
    evaluating the cost function any extra times.

    The minimizer evaluates the cost function first at the starting
    point, and each of its iterations ends at the point it evaluated
    last. So the most recent evaluation is always at the point being
    reported, and keeping it is enough.

    """

    def __init__(
        self,
        cost_fn: VariationalCostFunction,
        monitor: Callable[[IterationInfo], None],
    ):
        self.cost_fn = cost_fn
        self.monitor = monitor
        self.iteration = 0
        self.gradient0_norm: float | None = None
        self.j = 0.0
        self.gradient = np.empty(0)

    def cost_and_grad(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        """Passed to the minimizer in place of `embedded_cost_and_grad`."""
        self.j, self.gradient = self.cost_fn.embedded_cost_and_grad(z)
        if self.gradient0_norm is None:
            # The first evaluation is at the starting point, iteration 0.
            # The infinity norm is used because we want to know if any
            # component of the gradient remains large, not just if it is
            # reduced on average.
            self.gradient0_norm = float(np.linalg.norm(self.gradient, ord=np.inf))
            self.report(z)
        return self.j, self.gradient

    def callback(self, intermediate_result: OptimizeResult) -> None:
        """Called by the minimizer after each iteration."""
        # Scipy only passes an OptimizeResult to a callback whose parameter
        # is named intermediate_result.
        self.iteration += 1
        self.report(intermediate_result.x)

    def report(self, z: np.ndarray) -> None:
        # Extracting chi and the gradient makes new arrays, so the monitor
        # gets values that the minimizer can't change later.
        sphere = self.cost_fn.sphere
        chi = sphere.extract_spec_from_real(z)
        gradient_norm = float(np.linalg.norm(self.gradient, ord=np.inf))
        # Always set by the first evaluation, before the first report.
        assert self.gradient0_norm is not None
        self.monitor(
            IterationInfo(
                iteration=self.iteration,
                chi=chi,
                gradient=sphere.extract_spec_from_real(self.gradient),
                j=self.j,
                j_components=self.cost_fn.extract_j_components(self.j, chi),
                gradient_norm=gradient_norm,
                gradient_norm_ratio=gradient_norm / self.gradient0_norm,
            )
        )


class VariationalCostFunction(ABC):
    """
    Base class for incremental variational cost functions.

    Provides minimization with spectral-to-real embedding.

    """

    def __init__(
        self,
        sphere: Sphere,
        cvt: ControlVariableTransform,
        obs: Observations,
    ):
        self.sphere = sphere
        self.cvt = cvt
        self.obs_op = ObservationOperator(sphere, obs)
        self.obs = obs

    @abstractmethod
    def cost_and_grad(self, chi: SpecType) -> tuple[float, SpecType]:
        """Evaluate cost function and gradient at chi."""
        raise NotImplementedError

    def minimize(
        self,
        chi0: SpecType | None = None,
        options: dict[str, Any] | None = None,
        monitor: Callable[[IterationInfo], None] | None = None,
    ) -> MinimizationResult:
        """
        Minimize the cost function.

        Arguments
        ---------

        chi0
            The starting point of the minimization, zero (the
            background) by default.

        options
            Options for `scipy.optimize.minimize`, overriding the
            defaults set here.

        monitor
            Called with an `IterationInfo` for the starting point
            (iteration 0) and after each iteration of the minimization.
            Pass an `AssimilationMonitor` to print diagnostics.
            Monitoring does not add any evaluations of the cost
            function.

        """
        if chi0 is None:
            chi0 = zero_spectral_field(self.sphere)

        minimize_options = {
            "maxiter": 50,
            "gtol": 1e-5,
            "ftol": 1e-10,
        }
        minimize_options.update(options or {})

        fun: Callable[[np.ndarray], tuple[float, np.ndarray]]
        callback: Callable[[OptimizeResult], None] | None
        if monitor is None:
            fun, callback = self.embedded_cost_and_grad, None
        else:
            monitored = _MonitoredMinimization(self, monitor)
            fun, callback = monitored.cost_and_grad, monitored.callback

        # ty: ignore[no-matching-overload]
        result = minimize(
            fun=fun,
            x0=self.sphere.embed_spec_in_real(chi0),
            jac=True,
            method="L-BFGS-B",
            options=minimize_options,  # type: ignore[arg-type]
            callback=callback,
        )

        if not result.success:
            raise RuntimeError(f"minimization failed: {result}")

        chi_opt = self.sphere.extract_spec_from_real(result.x)
        return self.build_result(chi_opt, result)

    def build_result(
        self, chi: SpecType, scipy_result: OptimizeResult
    ) -> MinimizationResult:
        """Construct a MinimizationResult with cost breakdown."""
        # Transform the control variable chi to physical space and compute the full
        # increment
        dvrt_spec = self.cvt.forward(chi)
        increment = PerturbationState.from_spec(self.sphere, dvrt_spec)
        j_components = self.extract_j_components(scipy_result.fun, chi)

        return MinimizationResult(
            chi=chi,
            increment=increment,
            j=scipy_result.fun,
            j_components=j_components,
            scipy_result=scipy_result,
        )

    def extract_j_components(self, j: float, chi: SpecType) -> dict[str, float]:
        jb = 0.5 * self.sphere.spectral_inner_product(chi, chi)
        jo = j - jb
        return {"jb": jb, "jo": jo}

    def embedded_cost_and_grad(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        chi = self.sphere.extract_spec_from_real(z)
        j, grad_j = self.cost_and_grad(chi)
        return j, self.sphere.embed_spec_in_real(grad_j)


class CostFunction3DVar(VariationalCostFunction):
    """
    Incremental 3D-Var cost function.

        J(chi) = 1/2 * chi^T chi
               + 1/2 * (H U chi - d)^T R^-1 (H U chi - d)

    where d = y - H(x_b) is the innovation vector and U is the control
    variable transform such that dx = U chi.

    """

    def __init__(
        self,
        sphere: Sphere,
        cvt: ControlVariableTransform,
        obs: Observations,
        background: SpecType,
    ):
        """
        Create a 3D-Var cost function.

        Arguments
        ---------

        sphere
            The `Sphere` representing the assimilating model's geometry.
            This must be the same as the geometry used to compute the
            background input.

        cvt
            The control variable transform defining the background error
            covariances.

        obs
            The set of `Observations` to assimilate.

        background
            The background state at the analysis time, used to compute
            departures in the cost function.

        """
        super().__init__(sphere, cvt, obs)
        self.obs_error_variances = obs.error_variances

        # Calculate the innovation and the initial Jo value for the background.
        self.innovation = self.obs.values - self.obs_op.forward(background)
        self.jo_bg = 0.5 * np.sum((self.innovation**2) / self.obs_error_variances)

    @override
    def cost_and_grad(self, chi: SpecType) -> tuple[float, SpecType]:
        """Calculate 3D-Var cost function and gradient."""
        # Transform from the control variable chi to physical vorticity
        # increment dx.
        dx = self.cvt.forward(chi)

        # Apply the observation operator and calculate the residual for the
        # current increment.
        Hdx = self.obs_op.forward(dx)
        residual = Hdx - self.innovation

        # Evaluate the cost function components
        jb = 0.5 * self.sphere.spectral_inner_product(chi, chi)
        jo = 0.5 * np.sum((residual**2) / self.obs_error_variances)

        # And cost function gradients with respect to chi.
        # For the Jb gradient this is just chi.
        grad_jb = chi
        # For the Jo gradient we have to calculate the gradient with respect
        # to dx first, then apply the adjoint of the control variable transform
        # to yield the gradient with respect to chi.
        grad_dx_jo = self.obs_op.adjoint(residual / self.obs_error_variances)
        grad_chi_jo = self.cvt.adjoint(grad_dx_jo)

        return jb + jo, grad_jb + grad_chi_jo

    @override
    def extract_j_components(self, j: float, chi: SpecType) -> dict[str, float]:
        """
        Cost function components for 3D-Var.

        This adds ``"jo_bg"`` to the set of cost function components
        returned by the minimization.

        """
        j_components = super().extract_j_components(j, chi)
        j_components["jo_bg"] = self.jo_bg
        return j_components


class CostFunction4DVar(VariationalCostFunction):
    """
    Incremental 4D-Var cost function.

    J(chi) = 1/2 * chi^T chi
           + 1/2 * sum_k [
                (H M'_k U chi - d_k)^T
                R_k^-1
                (H M'_k U chi - d_k)
            ]

    where d_k = y_k - H_k(M_k(x_b)) is the innovation vector, U is the
    control variable transform such that dx = U chi and:

        M_k  = nonlinear model from t_0 to t_k
        M'_k = tangent linear model from t_0 to t_k
        H    = observation operator
        y_k  = observations at t_k

    """

    def __init__(
        self,
        sphere: Sphere,
        cvt: ControlVariableTransform,
        obs: Observations,
        background: SpecType,
        time_step: timedelta,
        window: Window,
        time_slots: dict[datetime, TimeSlot],
    ):
        """
        Create a 4D-Var cost function.

        Arguments
        ---------

        sphere
            The `Sphere` representing the assimilating model's geometry.
            This must be the same as the geometry used to compute the
            background input.

        cvt
            The control variable transform defining the background error
            covariances.

        obs
            The set of `Observations` to assimilate.

        background
            The background state at the start of the analysis window.

        time_step
            The time step of the assimilation models.

        window
            The time window over which observations are assimilated.

        time_slots
            The observation time slots indicating which observations are
            to be assimilated at what times during the analysis window.

        """
        super().__init__(sphere, cvt, obs)

        self.background = background
        self.obs_error_variances = obs.error_variances
        self.time_slots = time_slots

        # Check time step and window length are acceptable:
        if window.length % time_step:
            raise ValueError(
                f"time step of {time_step} is not compatible with a window "
                f"length of {window.length}"
            )
        # Check every time slot is at a model time within the window,
        # otherwise its observations would never be used:
        for time in time_slots:
            if not window.start <= time <= window.end or (time - window.start) % (
                time_step
            ):
                raise ValueError(
                    f"time slot at {time} is not at a model time step within "
                    f"the window {window.start} to {window.end} with time "
                    f"step {time_step}"
                )
        self.time_step = time_step
        self.window = window

        # Run a non-linear trajectory and determine the innovations per time
        # slot and the initial observation cost function.
        self.trajectory, self.innovation, self.jo_nonlinear = self.run_trajectory(
            self.background
        )

    def run_trajectory(
        self,
        initial_condition: SpecType,
    ) -> tuple[dict[datetime, State], dict[datetime, np.ndarray], float]:
        """
        Run a non-linear trajectory from a given initial condition to
        cover the whole analysis window. The innovation and observation
        cost function are calculated from the trajectory and returned
        along with the trajectory.

        """
        # Set up a nonlinear model with the given initial condition running
        # over the analysis window.
        traj_model = Model(
            self.sphere, self.time_step, reference_datetime=self.window.start
        )
        traj_model.initialize_spec(initial_condition)

        # We'll store the model state at each time step so it can be used as
        # the linearization point for the tangent linear and adjoint models.
        # We'll also record the innovations for each time where there are
        # observations and calculate a total Jo over all times where there are
        # observations available.
        state_t = {}
        innovation_t = {}
        jo = 0

        # Integrate the model forward one step at a time, pausing to check if
        # there are observations for the current time that we need to compute
        # innovations/cost function for.
        for time in run_with_snapshots(traj_model, self.window.length):
            # Always store the state
            state_t[time] = traj_model.state

            # Compute other quantities only when we have observations.
            if time in self.time_slots:
                time_slot = self.time_slots[time]

                # Compute the innovation with respect to the current model
                # state for the observations that are valid at the current
                # model time.
                H_xb_t = self.obs_op.forward(traj_model.state.vrt_spec, slot=time_slot)
                y_t = self.obs.values[time_slot.mask]
                innovation_t[time] = y_t - H_xb_t

                # Use the innovation to evaluate the nonlinear Jo at the
                # current time and add it to the total Jo.
                obs_error_variances_t = self.obs.error_variances[time_slot.mask]
                jo += 0.5 * np.sum((innovation_t[time] ** 2) / obs_error_variances_t)

        return state_t, innovation_t, jo

    @override
    def cost_and_grad(self, chi: SpecType) -> tuple[float, SpecType]:
        """Compute the 4D-Var cost function and gradient."""
        # Transform from the control variable chi to physical vorticity
        # increment dx.
        dx = self.cvt.forward(chi)

        # Set up a tangent linear model linearized about the nonlinear
        # trajectory computed when the cost function was set up. This model
        # will be used to evolve the initial time increment through the
        # assimilation window.
        tl_model = TLModel(
            self.sphere,
            self.trajectory,
            self.time_step,
            reference_datetime=self.window.start,
        )
        tl_model.initialize_spec(dx)

        # We'll record the residuals for each time where there are observations
        # and calculate a total Jo over all times where there are observations
        # available.
        obs_error_variances_t = {}
        residuals_t = {}
        jo = 0

        # Run the TL model forward one step at a time, pausing at times where
        # there are observations to compute the residuals and Jo.
        for time in run_with_snapshots(tl_model, self.window.length):
            if time in self.time_slots:
                time_slot = self.time_slots[time]
                H_dx_t = self.obs_op.forward(tl_model.state.dvrt_spec, slot=time_slot)
                residuals_t[time] = H_dx_t - self.innovation[time]
                obs_error_variances_t[time] = self.obs.error_variances[time_slot.mask]
                jo += 0.5 * np.sum(
                    (residuals_t[time] ** 2) / obs_error_variances_t[time]
                )

        # Now set up an adjoint model linearized about the same trajectory as
        # the tangent linear model. This will be used to calculate the gradient
        # of the observation cost function. The adjoint is initialized with
        # zero forcing, forcing is added at each time where observations are
        # available.
        adjoint_model = AdjointModel(
            self.sphere,
            self.trajectory,
            start_time=self.window.length,
            time_step=self.time_step,
            reference_datetime=self.window.start,
        )
        adjoint_model.initialize_spec(zero_spectral_field(self.sphere))

        # Run the adjoint model *backwards* in time from the end of the window
        # to the start, pausing every time where residuals were calculated.
        for time in run_adjoint_with_snapshots(adjoint_model, self.window.length):
            if time in self.time_slots:
                # The adjoint is forced by the gradient of the cost function
                # with respect to the current time increment (this is basically
                # the 3D-Var Jo gradient, but evaluated for each time
                # separately).
                time_slot = self.time_slots[time]
                forcing = self.obs_op.adjoint(
                    residuals_t[time] / obs_error_variances_t[time], slot=time_slot
                )
                adjoint_model.add_forcing(forcing)

        # The gradient of Jo with respect to the initial increment is the
        # final state of the adjoint integration (at the initial time since it
        # was integrated backwards). However, we need the gradient with respect
        # to chi, so we need to apply the chain rule which results in applying
        # the adjoint of the control variable transform:
        grad_dx_jo = adjoint_model.state.sens_spec
        grad_chi_jo = self.cvt.adjoint(grad_dx_jo)

        # The background cost function penalises the total departure from
        # the background: Jb = 0.5 * <chi, chi>.
        jb = 0.5 * self.sphere.spectral_inner_product(chi, chi)
        grad_jb = chi

        return jb + jo, grad_jb + grad_chi_jo

    @override
    def extract_j_components(self, j: float, chi: SpecType) -> dict[str, float]:
        """
        Cost function components for 4D-Var.

        This adds ``"jo_nonlinear"`` to the set of cost function
        components returned by the minimization.

        """
        jo_components = super().extract_j_components(j, chi)
        jo_components["jo_nonlinear"] = self.jo_nonlinear
        return jo_components
