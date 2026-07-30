"""Barotropic vorticity equation model"""

from datetime import datetime, timedelta
from typing import Optional

import numpy as np

from barotropic.damping import (
    SpectralDamping,
    DEFAULT_SPECTRAL_DAMPING,
    resolve_damping,
)
from barotropic.initialization import from_vrt_grid, from_vrt_spec
from barotropic.io import State
from barotropic.time_step import leapfrog, StepController3Level
from barotropic.transforms import GridType, SpecType, Sphere


class Model:
    """A barotropic vorticity equation model."""

    def __init__(
        self,
        sphere: Sphere,
        time_step: int,
        reference_datetime: Optional[datetime] = None,
        damping: Optional[SpectralDamping] = DEFAULT_SPECTRAL_DAMPING,  # type: ignore
        time_filter_coefficient: float = 0.04,
    ) -> None:
        """
        Define a barotropic model.

        Arguments
        ---------

        sphere
            The sphere defining the model geometry and providing the
            spectral transforms functionality.

        time_step
            The model time step in seconds.

        reference_datetime
            A reference date/time to define the integration period.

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
        self.time = 0
        self.dt = time_step
        self.datetime = reference_datetime or datetime(1, 1, 1, 0)
        self.sphere = sphere
        self.damping = resolve_damping(damping, sphere)
        self.time_filter_coefficient = time_filter_coefficient
        self.step_controller = StepController3Level()
        self.is_initialized = False

        # Pre-allocate arrays used for state storage and intermediate
        # computations in time-stepping.
        def gpfield():
            return np.zeros(self.sphere.grid_shape, dtype=np.float64)

        def spfield(time=False):
            shape = (2,) + self.sphere.spec_shape if time else self.sphere.spec_shape
            return np.zeros(shape, dtype=np.complex128)

        self.vrt_spec = spfield(time=True)
        self.zero_spec = spfield()
        self.vrt_grid = gpfield()
        self.u_grid = gpfield()
        self.v_grid = gpfield()
        self.dudt = gpfield()
        self.dvdt = gpfield()
        self.dvrtdt = spfield()
        self.pv = gpfield()

    @property
    def state(self) -> State:
        """The current model state."""
        return State.from_spec(self.sphere, self.vrt_spec[self.step_controller.current])

    def initialize_grid(self, vrt_grid: GridType) -> None:
        """
        Initialize the model with a vorticity field in grid space.

        Arguments
        ---------

        vrt_grid
            An array of relative vorticity values on the model grid. The
            shape and orientation of the array should match the geometry
            given by the models `Sphere` definition (`Model.sphere`).

        """
        if self.is_initialized:
            raise ValueError("model is already initialized, cannot reinitialize")

        (
            self.vrt_spec[self.step_controller.current],
            self.vrt_grid[:],
            self.u_grid[:],
            self.v_grid[:],
        ) = from_vrt_grid(self.sphere, vrt_grid)
        self.is_initialized = True

    def initialize_spec(self, vrt_spec: SpecType) -> None:
        """
        Initialize the model with a vorticity field in spectral space.

        Arguments
        ---------

        vrt_spec
            An array of relative vorticity values in model spectral
            space. The shape and organization of the array should match
            that given by the models `Sphere` definition
            (`Model.sphere`).

        """
        if self.is_initialized:
            raise ValueError("model is already initialized, cannot reinitialize")

        (
            self.vrt_spec[self.step_controller.current],
            self.vrt_grid[:],
            self.u_grid[:],
            self.v_grid[:],
        ) = from_vrt_spec(self.sphere, vrt_spec)
        self.is_initialized = True

    def step(self) -> None:
        """
        Step the model forward by one time step.

        Normally you would not call this method directly, but use one of
        the higher level runner functions:

          * `integration.run`
          * `integration.run_with_history`
          * `integration.run_with_snapshots`

        """
        if not self.is_initialized:
            raise RuntimeError(
                "stepping an uninitialized model is not allowed, call one of "
                "initialize_grid() or initialize_spec() before calling step()"
            )

        previous, current, future = self.step_controller.indices

        if previous == current:
            dt = self.dt
        else:
            dt = 2 * self.dt

        self.pv[:] = self.vrt_grid + self.sphere.coriolis

        self.dudt[:] = self.pv * self.v_grid
        self.dvdt[:] = -self.pv * self.u_grid

        self.dvrtdt[:], _ = self.sphere.uv_grid_to_vrtdiv_spec(self.dudt, self.dvdt)

        if self.damping is not None:
            self.damping.apply(self.vrt_spec[previous], self.dvrtdt, dt)

        leapfrog(
            self.vrt_spec,
            self.dvrtdt,
            dt,
            self.time_filter_coefficient,
            self.step_controller,
        )

        self.vrt_grid[:] = self.sphere.spec_to_grid(self.vrt_spec[future])
        self.u_grid[:], self.v_grid[:] = self.sphere.vrtdiv_spec_to_uv_grid(
            self.vrt_spec[future], self.zero_spec
        )

        self.step_controller.advance()
        self.time += self.dt
        self.datetime += timedelta(seconds=self.dt)
