"""Tools for time integration of models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Generator, Optional

from barotropic.io import OutputEncoder
from barotropic.protocols import AdjointModel, ForwardModel


def run(model: ForwardModel, run_time_seconds: int) -> None:
    """
    Run the model for a fixed amount of time.

    The model's state history will not be saved, only the ending
    state will be accessible. Use this method if you just want to
    examine the final state of the model.

    If you want to build up a history of states at fixed time
    intervals you should use the `run_with_history` function instead.

    Alternatively, the `run_with_snapshots` function can be used to
    pause the model integration at some frequency to interact with
    the model object in any way you wish.

    Arguments
    ---------

    model
        A model conforming to the `RunnableModel` protocol.

    run_time_seconds
        The total number of seconds the model should be integrated.

    """
    while model.time < run_time_seconds:
        model.step()


def run_adjoint(model: AdjointModel, run_time_seconds: int) -> None:
    """
    Run the adjoint model backward for a fixed amount of time.

    The model integrates backward from its current time toward time 0.

    Arguments
    ---------

    model
        An adjoint model that steps backward in time.

    run_time_seconds
        The total number of seconds to integrate backward.

    """
    target_time = model.time - run_time_seconds
    while model.time > target_time:
        model.adjoint_step()


def run_with_history(
    model: ForwardModel,
    run_time_seconds: int,
    save_interval_seconds: Optional[int] = None,
) -> dict[datetime, Any]:
    """
    Integrate the model for a given amount of time saving the model
    state history at specific intervals.

    Use this when you want to save state history at fixed intervals,
    the result will be a time series of model states in a dictionary
    where keys are datetimes and values are whatever the model returns
    from its `state` property.

    Arguments
    ---------

    model
        A model conforming to the `ForwardModel` protocol.

    run_time_seconds
        The total number of seconds the model should be integrated.

    save_interval_seconds
        The interval between state histories in the time series. If not
        given it will be set to the model time step, resulting in output
        every model time step.

    """
    save_interval = save_interval_seconds or model.dt
    if save_interval % model.dt:
        raise ValueError(
            f"save_interval_seconds must be a multiple of the model time step which is {model.dt} s"
        )

    time_series = {}
    for _, mdatetime in run_with_snapshots(
        model, run_time_seconds, snapshot_interval=save_interval
    ):
        time_series[mdatetime] = model.state

    return time_series


def run_with_history_encoded(
    output_encoder: OutputEncoder,
    model: ForwardModel,
    run_time_seconds: int,
    save_interval_seconds: Optional[int] = None,
) -> Any:
    """
    Integrate the model for a given amount of time saving the model
    state history at specific intervals and encoding the output via an
    `OutputEncoder`.

    See `run_with_history` for further documentation.

    """
    state_dict = run_with_history(model, run_time_seconds, save_interval_seconds)
    return output_encoder.encode_state_dict(state_dict)


def run_adjoint_with_history(
    model: AdjointModel,
    run_time_seconds: int,
    save_interval_seconds: Optional[int] = None,
) -> dict[datetime, Any]:
    """
    Integrate the adjoint model backwards for a given amount of time
    saving the model state history at specific intervals.

    Use this when you want to save state history at fixed intervals,
    the result will be a time series of adjoint model states in a
    dictionary where keys are datetimes and values are whatever the
    model returns from its `state` property.

    Arguments
    ---------

    model
        A model conforming to the `AdjointModel` protocol.

    run_time_seconds
        The total number of seconds the model should be integrated.

    save_interval_seconds
        The interval between state histories in the time series. If not
        given it will be set to the model time step, resulting in output
        every model time step.

    """
    save_interval = save_interval_seconds or model.dt
    if save_interval % model.dt:
        raise ValueError(
            f"save_interval_seconds must be a multiple of the model time step which is {model.dt} s"
        )

    time_series = {}
    for _, mdatetime in run_adjoint_with_snapshots(
        model, run_time_seconds, snapshot_interval=save_interval
    ):
        time_series[mdatetime] = model.state

    return time_series


def run_with_snapshots(
    model: ForwardModel,
    run_time_seconds: int,
    snapshot_interval: Optional[int] = None,
    snapshot_start: int = 0,
) -> Generator[tuple[int, datetime], None, None]:
    """
    Integrate the model for a given amount of time, pausing at
    specified intervals to interact with the model object.

    Arguments
    ---------

    model
        A model conforming to the `ForwardModel` protocol.

    run_time_seconds
        The total number of seconds the model should be integrated.

    snapshot_interval
        The number of seconds between each snapshot. This must be a
        multiple of the model time step. If not given it will be
        set to the model time step (i.e. the model will pause every
        time step).

    snapshot_start
        The number of seconds into the run before the first snapshot
        happens. The default value is ``0``, resulting in a snapshot
        at the initial time, and then every ``snapshot_interval``
        seconds thereafter.

    """
    snapshot_interval = snapshot_interval or model.dt
    if snapshot_interval % model.dt:
        raise ValueError(
            f"snapshot_interval must be a multiple of the model time step which is {model.dt} s"
        )

    start_time = model.time
    end_time = start_time + run_time_seconds

    # Yield at the starting time only if snapshot_start indicates it is wanted
    if start_time >= snapshot_start:
        yield model.time, model.datetime

    # Yield at subsequent times that are multiples of the snapshot_interval
    while model.time < end_time:
        model.step()
        elapsed_time = model.time - start_time
        if elapsed_time % snapshot_interval == 0 and model.time >= snapshot_start:
            yield model.time, model.datetime


def run_adjoint_with_snapshots(
    model: AdjointModel,
    run_time_seconds: int,
    snapshot_interval: Optional[int] = None,
    snapshot_start: Optional[int] = None,
) -> Generator[tuple[int, datetime], None, None]:
    """
    Integrate the adjoint model backwards for a given amount of time,
    pausing at specified intervals to interact with the model object.

    Arguments
    ---------

    model
        A model conforming to the `AdjointModel` protocol.

    run_time_seconds
        The total number of seconds the model should be integrated.

    snapshot_interval
        The number of seconds between each snapshot. This must be a
        multiple of the model time step. If not given it will be
        set to the model time step (i.e. the model will pause every
        time step).

    snapshot_start
        The number of seconds into the run before the first snapshot
        happens. The default value is ``None``, resulting in a snapshot
        at the initial time, and then every ``snapshot_interval``
        seconds thereafter.

    """
    snapshot_interval = snapshot_interval or model.dt
    if snapshot_interval % model.dt:
        raise ValueError(
            f"snapshot_interval must be a multiple of the model time step which is {model.dt} s"
        )

    start_time = model.time
    target_time = start_time - run_time_seconds

    if snapshot_start is None:
        snapshot_start = start_time

    # Yield at the starting time only if snapshot_start indicates it is wanted
    if start_time <= snapshot_start:
        yield model.time, model.datetime

    # Yield at antecedent times that are multiples of the snapshot_interval
    while model.time > target_time:
        model.adjoint_step()
        elapsed_time = start_time - model.time
        if elapsed_time % snapshot_interval == 0 and model.time <= snapshot_start:
            yield model.time, model.datetime
