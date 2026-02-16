"""Time stepping and step management"""

from dataclasses import dataclass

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
    dt: int,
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
        The time step in seconds.

    time_filter_coefficient
        The Robert-Asselin filter coefficient for time integration.

    step_controller
        A step controller used for the selection of time level indices.
        The step controller *will not* be advanced during the time step.

    """
    previous, current, future = step_controller.indices
    if previous == current:
        # previous == current so use previous to compute future before applying the filter
        x[future] = x[previous] + dt * dxdt
        x[current] += time_filter_coefficient * (
            x[previous] - 2 * x[current] + x[future]
        )

    else:
        # previous == future => use previous everywhere it is needed before overwriting as future
        x[current] += time_filter_coefficient * (x[previous] - 2 * x[current])
        x[future] = x[previous] + dt * dxdt
        x[current] += time_filter_coefficient * x[future]
