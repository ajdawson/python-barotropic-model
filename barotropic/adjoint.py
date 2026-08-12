"""Adjoint of the barotropic vorticity equation tangent-linear model."""

from datetime import datetime, timedelta
from typing import Optional

import numpy as np

from barotropic.damping import (
    SpectralDamping,
    DEFAULT_SPECTRAL_DAMPING,
    resolve_damping,
)
from barotropic.io import State, AdjointState
from barotropic.time_step import leapfrog_adjoint, AdjointStepController
from barotropic.transforms import GridType, SpecType, Sphere


class Model:
    """
    Adjoint of the linearised barotropic vorticity equation model.

    This model integrates backward in time, applying the adjoint
    (transpose) of each tangent-linear model operation in reverse
    order. It requires a trajectory from the nonlinear model to
    provide the linearisation point.

    """

    def __init__(
        self,
        sphere: Sphere,
        trajectory: dict[datetime, State],
        start_time: timedelta,
        time_step: timedelta,
        reference_datetime: Optional[datetime] = None,
        damping: Optional[SpectralDamping] = DEFAULT_SPECTRAL_DAMPING,  # type: ignore
        time_filter_coefficient: float = 0.04,
    ) -> None:
        """
        Define an adjoint barotropic model.

        The model integrates backward in time from ``start_time``
        toward time 0. The trajectory of the nonlinear model must
        be provided for the linearisation point. The nonlinear model
        that generated the trajectory is assumed to have started at
        time 0.

        Arguments
        ---------

        sphere
            The sphere defining the model geometry and providing the
            spectral transforms functionality.

        trajectory
            The trajectory round which the model is linearized.

        start_time
            The time after the reference time at which the backward
            integration begins. Must be a positive multiple of the time
            step.

        time_step
            The model time step.

        reference_datetime
            A reference date/time to define the integration period. Note
            that this is the date/time at time=0 which is the end step
            of the backward integration.

        damping
            A `SpectralDamping` instance that the model will use to
            apply damping in spectral space. If not given, it will use
            the default spectral damping for the given sphere. If you
            don't want any spectral damping to be applied you need to
            pass ``None`` to turn it off.

        time_filter_coefficient
            The Robert-Asselin time filter coefficient used in the time
            integration. Default value is 0.04.

        """
        if start_time.total_seconds() <= 0 or start_time % time_step:
            raise ValueError(
                f"start_time must be a positive multiple of the time step "
                f"({time_step}), got {start_time}"
            )

        self.dt = time_step
        self.reference_datetime = reference_datetime or datetime(1, 1, 1, 0)
        self.datetime = self.reference_datetime + start_time
        self.sphere = sphere
        self.trajectory = trajectory
        self.damping = resolve_damping(damping, sphere)
        self.time_filter_coefficient = time_filter_coefficient
        total_forward_steps = start_time // time_step
        self.step_controller = AdjointStepController(total_forward_steps)
        self.is_initialized = False

        # Pre-allocate arrays used for state storage and intermediate
        # computations in time-stepping.
        def gpfield():
            return np.zeros(self.sphere.grid_shape, dtype=np.float64)

        def spfield(time=False):
            shape = (2,) + self.sphere.spec_shape if time else self.sphere.spec_shape
            return np.zeros(shape, dtype=np.complex128)

        self.adj_dvrt_spec = spfield(time=True)
        self.zero_spec = spfield()

        # Intermediate adjoint variables for grid-space quantities.
        # These carry the adjoint of the diagnostic fields between
        # steps (via H*/G*) and are initialized to zero because they
        # receive no direct forcing.
        self.adj_dvrt_grid = gpfield()
        self.adj_du_grid = gpfield()
        self.adj_dv_grid = gpfield()
        self.adj_ddudt = gpfield()
        self.adj_ddvdt = gpfield()
        self.adj_ddvrtdt = spfield()
        self.pv = gpfield()

    @property
    def state(self) -> AdjointState:
        """
        The current model state.

        This includes the contribution from the adjoint grid-space
        variables that has not yet been folded into the spectral
        state, so it is the complete adjoint of the vorticity state at
        the current time.

        """
        return AdjointState.from_spec(
            self.sphere,
            self.adj_dvrt_spec[self.step_controller.current] + self._pending_spec(),
        )

    def _pending_spec(self) -> SpecType:
        """
        The adjoint of the current vorticity state held in the adjoint
        grid-space variables. This is the adjoint of the diagnostic
        calculation of the grid fields from the spectral state (G*
        and H*).

        """
        adj_from_uv, _ = self.sphere.vrtdiv_spec_to_uv_grid_adjoint(
            self.adj_du_grid, self.adj_dv_grid
        )
        return self.sphere.spec_to_grid_adjoint(self.adj_dvrt_grid) + adj_from_uv

    def initialize_grid(self, adj_forcing: GridType) -> None:
        """
        Initialize the adjoint model with adjoint vorticity forcing
        in grid space.

        Arguments
        ---------

        adj_forcing
            An array of adjoint vorticity forcing on the model grid,
            a gradient with respect to the sphere's grid inner product.
            This will be transformed to spectral space, where it is the
            same gradient with respect to the spectral inner product.

        """
        if self.is_initialized:
            raise ValueError("model is already initialized, cannot reinitialize")
        self.adj_dvrt_spec[self.step_controller.current] = self.sphere.grid_to_spec(
            adj_forcing
        )
        self.is_initialized = True

    def initialize_spec(self, adj_forcing: SpecType) -> None:
        """
        Initialize the adjoint model with adjoint vorticity forcing
        in spectral space.

        Arguments
        ---------

        adj_forcing
            An array of adjoint vorticity spectral coefficients.

        """
        if self.is_initialized:
            raise ValueError("model is already initialized, cannot reinitialize")
        self.adj_dvrt_spec[self.step_controller.current] = adj_forcing.copy()
        self.is_initialized = True

    def add_forcing(self, adj_forcing: SpecType) -> None:
        """
        Add a forcing term to the current adjoint state.

        Arguments
        ---------

        adj_forcing
            An array of forcing spectral coefficients.

        """
        self.adj_dvrt_spec[self.step_controller.current] += adj_forcing

    def adjoint_step(self) -> None:
        """
        Step the adjoint model backward by one time step.

        Applies the adjoint of one tangent-linear step. Operations
        from the TL step are processed in reverse order, each replaced
        by its transpose.

        The tangent-linear step consists of (in forward order):

            (A) pv = traj.vrt_grid + coriolis
            (B) dudt = dvrt_grid * traj.v + pv * dv_grid
            (C) dvdt = -dvrt_grid * traj.u - pv * du_grid
            (D) dvrtdt, _ = uv_grid_to_vrtdiv_spec(dudt, dvdt)
            (E) damping.apply(dvrt_spec[previous], dvrtdt, dt)
            (F) leapfrog(dvrt_spec, dvrtdt, dt, e, step_controller)
            (G) dvrt_grid = spec_to_grid(dvrt_spec[future])
            (H) du, dv = vrtdiv_spec_to_uv_grid(dvrt_spec[future], 0)

        This adjoint step applies H*, G*, F*, E*, D*, C*, B* in order.

        Normally you would not call this method directly, but use one of
        the higher level runner functions:

          * `integration.run_adjoint`
          * `integration.run_adjoint_with_history`
          * `integration.run_adjoint_with_snapshots`

        """
        if not self.is_initialized:
            raise RuntimeError(
                "stepping an uninitialized model is not allowed, call one of "
                "initialize_grid() or initialize_spec() "
                "before calling adjoint_step()"
            )

        if self.datetime == self.reference_datetime:
            raise RuntimeError(
                "cannot step the adjoint model: integration has already reached time 0"
            )

        # Undo the forward step's final advance and time increment.
        self.datetime -= self.dt
        self.step_controller.retreat()
        previous, current, future = self.step_controller.indices

        if previous == current:
            dt = self.dt
        else:
            dt = 2 * self.dt

        traj = self.trajectory[self.datetime]
        self.pv[:] = traj.vrt_grid + self.sphere.coriolis

        # ---------------------------------------------------------------
        # H*: Adjoint of vrtdiv_spec_to_uv_grid
        #
        # Forward: (du, dv) = vrtdiv_spec_to_uv_grid(vrt_spec[future], 0)
        # Adjoint: adj_vrt_spec[future] += vrtdiv_spec_to_uv_grid_adjoint(adj_u, adj_v)[0]
        # ---------------------------------------------------------------
        adj_vrt_from_uv, _ = self.sphere.vrtdiv_spec_to_uv_grid_adjoint(
            self.adj_du_grid, self.adj_dv_grid
        )

        # ---------------------------------------------------------------
        # G*: Adjoint of spec_to_grid
        #
        # Forward: dvrt_grid = spec_to_grid(vrt_spec[future])
        # Adjoint: adj_vrt_spec[future] += spec_to_grid_adjoint(adj_vrt_grid)
        # ---------------------------------------------------------------
        adj_vrt_from_grid = self.sphere.spec_to_grid_adjoint(self.adj_dvrt_grid)

        self.adj_dvrt_spec[future] += adj_vrt_from_uv + adj_vrt_from_grid

        # ---------------------------------------------------------------
        # F*: Adjoint of leapfrog
        # ---------------------------------------------------------------
        leapfrog_adjoint(
            self.adj_dvrt_spec,
            self.adj_ddvrtdt,
            dt,
            self.time_filter_coefficient,
            self.step_controller,
        )

        # ---------------------------------------------------------------
        # E*: Adjoint of damping
        #
        # Forward: modifies dvrtdt using vrt_spec[previous] and dvrtdt
        # Adjoint: modifies adj_dvrtdt and accumulates into adj_vrt_spec[previous]
        # ---------------------------------------------------------------
        if self.damping is not None:
            self.damping.apply_adjoint(
                self.adj_dvrt_spec[previous], self.adj_ddvrtdt, dt
            )

        # ---------------------------------------------------------------
        # D*: Adjoint of uv_grid_to_vrtdiv_spec
        #
        # Forward: dvrtdt, _ = uv_grid_to_vrtdiv_spec(dudt, dvdt)
        # Adjoint: (adj_dudt, adj_dvdt) = uv_grid_to_vrtdiv_spec_adjoint(adj_dvrtdt, 0)
        # ---------------------------------------------------------------
        self.adj_ddudt[:], self.adj_ddvdt[:] = (
            self.sphere.uv_grid_to_vrtdiv_spec_adjoint(self.adj_ddvrtdt, self.zero_spec)
        )

        # ---------------------------------------------------------------
        # B*, C*: Adjoint of tendency computation
        #
        # Forward B: dudt = dvrt_grid * traj.v + pv * dv_grid
        # Forward C: dvdt = -dvrt_grid * traj.u - pv * du_grid
        #
        # Adjoint:
        #   adj_dvrt_grid = adj_dudt * traj.v - adj_dvdt * traj.u
        #   adj_dv_grid   = adj_dudt * pv
        #   adj_du_grid   = -adj_dvdt * pv
        # ---------------------------------------------------------------
        self.adj_dvrt_grid[:] = (
            self.adj_ddudt * traj.v_grid - self.adj_ddvdt * traj.u_grid
        )
        self.adj_dv_grid[:] = self.adj_ddudt * self.pv
        self.adj_du_grid[:] = -self.adj_ddvdt * self.pv

        # After the final step (time reaches 0), fold the remaining
        # grid-space adjoint variables back into the spectral state.
        # These represent the adjoint of the forward model's initial
        # diagnostic step, which has no preceding adjoint step to
        # process them. They are then zeroed so that they are not
        # counted again by the state property.
        if self.datetime == self.reference_datetime:
            self.adj_dvrt_spec[current] += self._pending_spec()
            self.adj_dvrt_grid[:] = 0
            self.adj_du_grid[:] = 0
            self.adj_dv_grid[:] = 0
