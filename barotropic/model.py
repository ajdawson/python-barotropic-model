"""Barotropic vorticity equation model"""

from typing import Optional

import numpy as np

from barotropic.damping import SpectralDamping
from barotropic.initialization import from_vrt_grid, from_vrt_spec
from barotropic.io import FieldType, IOProvider, XarrayIO
from barotropic.protocols.model import IState
from barotropic.time_step import leapfrog, StepController3Level
from barotropic.transforms import GridType, SpecType, Sphere


class Model:
    """A barotropic vorticity equation model."""

    def __init__(
        self,
        sphere: Sphere,
        time_step: int,
        damping: Optional[SpectralDamping] = None,
        time_filter_coefficient: float = 0.04,
        io_interface_class: type[IOProvider] = XarrayIO,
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

        damping
            A `SpectralDamping` instance that the model will use to
            apply damping in spectral space. If not given, no damping
            will be applied.

        time_filter_coefficient
            The Robert-Asselin time filter coefficient used in the time
            integration. Default value is 0.04.

        io_interface_class
            A class that the model will use for handling IO. It should
            implement the same interface as the `barotropic.io.XarrayIO`
            class, which is the default if not specified.

        """
        self.time = 0
        self.dt = time_step
        self.sphere = sphere
        self.damping = damping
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

        # This dictionary defines which fields can be output by this model,
        # and some metadata for them. The format of the values is
        #
        #    (field_type, metadata_dict)
        #
        # The field type should be a member of the FieldType enum, the
        # metadata dictionary may be empty.
        output_fields = {
            "vrt_grid": (
                FieldType.GRIDPOINT,
                {
                    "standard_name": "atmosphere_upward_relative_vorticity",
                    "units": "s-1",
                },
            ),
            "u_grid": (
                FieldType.GRIDPOINT,
                {"standard_name": "eastward_wind", "units": "m s-1"},
            ),
            "v_grid": (
                FieldType.GRIDPOINT,
                {"standard_name": "northward_wind", "units": "m s-1"},
            ),
            "vrt_spec": (FieldType.SPECTRAL, {}),
        }

        # Set up the IO interface for the model, this controls how the model
        # state is output. The optional argument io_interface_class can be
        # used to specify how the output is represented, but the default is
        # to use an xarray Dataset via the XarrayIO class.
        self.io_interface = io_interface_class(sphere, output_fields)

    @property
    def state(self):
        """The current model state represented by the IO interface."""
        return self.io_interface.build_state(
            self.time,
            {
                "vrt_spec": self.vrt_spec[self.step_controller.current].copy(),
                "vrt_grid": self.vrt_grid.copy(),
                "u_grid": self.u_grid.copy(),
                "v_grid": self.v_grid.copy(),
            },
        )

    @property
    def istate(self) -> IState:
        """The current model state arrays."""
        return IState(
            vrt_spec=self.vrt_spec[self.step_controller.current],
            vrt_grid=self.vrt_grid,
            u_grid=self.u_grid,
            v_grid=self.v_grid,
        )

    def initialize_with_vrt_grid(self, vrt_grid: GridType) -> None:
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

    def initialize_with_vrt_spec(self, vrt_spec: SpecType) -> None:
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
                "initialize_with_vrt_grid() or initialize_with_vrt_spec() "
                "before calling step()"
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
