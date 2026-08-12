"""Time stepping and step management"""

from dataclasses import dataclass
from datetime import timedelta

from numpy.typing import NDArray


@dataclass
class StepController3Level:
    """
    Represent time level indices for a 3 time level integrator with two
    levels in storage.

    """

    previous: int = 0
    current: int = 0
    future: int = 1

    def advance(self) -> None:
        """
        Advance indices to the next step.

        This method should be called each time a time step has been
        completed.

        """
        self.previous = self.current
        self.current = self.future
        self.future = self.previous

    @property
    def is_initial_step(self) -> bool:
        return self.previous == self.current

    @property
    def indices(self) -> tuple[int, int, int]:
        """The (``previous``, ``current``, ``next``) indices tuple."""
        return self.previous, self.current, self.future


def leapfrog(
    x: NDArray,
    dxdt: NDArray,
    dt: timedelta,
    time_filter_coefficient: float,
    step_controller: StepController3Level,
) -> None:
    """
    Integrate forward in time using a leapfrog scheme.

    Arguments
    ---------

    x
        The state array, whose first dimension is the time level and
        should have length 2. This state array is modified in-place.

    dxdt
        An array of the state tendencies.

    dt
        The time step.

    time_filter_coefficient
        The Robert-Asselin filter coefficient for time integration.

    step_controller
        A step controller used for the selection of time level indices.
        The step controller *will not* be advanced during the time step.

    """
    previous, current, future = step_controller.indices
    dt_s = dt.total_seconds()

    if previous == current:
        # previous == current so use previous to compute future before applying the filter
        x[future] = x[previous] + dt_s * dxdt
        x[current] += time_filter_coefficient * (
            x[previous] - 2 * x[current] + x[future]
        )

    else:
        # previous == future => use previous everywhere it is needed before overwriting as future
        x[current] += time_filter_coefficient * (x[previous] - 2 * x[current])
        x[future] = x[previous] + dt_s * dxdt
        x[current] += time_filter_coefficient * x[future]


@dataclass
class AdjointStepController:
    """
    Step controller for adjoint model backward integration.

    Holds the same (``previous``, ``current``, ``future``) indices that
    a `StepController3Level` would hold after ``step`` forward advances.
    Calling `retreat` at the start of an adjoint step restores the
    indices used by the forward step being adjoined.

    """

    step: int

    def __post_init__(self):
        if self.step < 1:
            raise ValueError("step must be at least 1")
        if self.step % 2:
            self.previous, self.current, self.future = 0, 1, 0
        else:
            self.previous, self.current, self.future = 1, 0, 1

    def retreat(self) -> None:
        """Inverse of `StepController3Level.advance`."""
        if self.step == 0:
            raise RuntimeError("cannot retreat past the initial step")
        self.step -= 1
        self.current, self.future = self.previous, self.current
        self.previous = self.current if self.step == 0 else self.future

    @property
    def indices(self) -> tuple[int, int, int]:
        """The (``previous``, ``current``, ``future``) indices tuple."""
        return self.previous, self.current, self.future


def leapfrog_adjoint(
    x: NDArray,
    dxdt: NDArray,
    dt: timedelta,
    time_filter_coefficient: float,
    step_controller: AdjointStepController,
) -> None:
    """
    Adjoint of the leapfrog time integration with Robert-Asselin filter.

    This is the transpose of `leapfrog`. The step controller must hold
    the indices used by the forward step being adjoined, so that
    ``x[current]`` and ``x[future]`` hold the adjoints of the forward
    step's filtered current and future outputs. On return ``x[current]``
    and ``x[previous]`` hold the adjoints of the forward step's current
    and previous inputs.

    The adjoint tendency is written into dxdt (overwriting its contents).
    The adjoint state array x is updated in-place.

    Arguments
    ---------

    x
        The adjoint state array with time level as first dimension
        (length 2). Modified in-place.

    dxdt
        Output array for the adjoint tendency. Overwritten in-place.

    dt
        The time step matching the corresponding forward step (dt for
        Euler, 2*dt for leapfrog).

    time_filter_coefficient
        The Robert-Asselin filter coefficient.

    step_controller
        An adjoint step controller, already retreated to the forward
        step being adjoined.

    """
    # Forward mapping:
    #   x_c_out = (1-2e)*x_c + 2e*x_p + e*dt*dxdt
    #   x_f_out = x_p + dt*dxdt
    #
    # Adjoint:
    #   dxdt_adj = e*dt * x_c_out_adj + dt * x_f_out_adj
    #   x_c_adj  = (1-2e) * x_c_out_adj
    #   x_p_adj  = 2e * x_c_out_adj + x_f_out_adj
    e = time_filter_coefficient
    previous, current, future = step_controller.indices
    dt_s = dt.total_seconds()

    dxdt[:] = e * dt_s * x[current] + dt_s * x[future]
    x[future] += 2 * e * x[current]
    x[current] *= 1 - 2 * e

    if previous == current:
        # previous == current => move x_p_adj into the shared slot; the
        # forward step overwrote x[future] so its adjoint is zero
        x[current] += x[future]
        x[future] = 0
