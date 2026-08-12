"""Test model integration functions."""

from datetime import datetime, timedelta

import pytest

from barotropic.integration import (
    run,
    run_with_history,
    run_with_snapshots,
    run_adjoint,
    run_adjoint_with_snapshots,
)


class MockForwardModel:
    def __init__(self, time_step: timedelta):
        self.dt = time_step
        self.initial_time = datetime(2000, 1, 1)
        self.datetime = self.initial_time
        self.state_calls = []
        self.step_calls = 0

    @property
    def state(self):
        self.state_calls.append(self.datetime)

    def step(self):
        self.datetime += self.dt
        self.step_calls += 1


class MockAdjointModel:
    def __init__(self, time_step: timedelta, run_length: timedelta):
        self.dt = time_step
        self.initial_time = datetime(2000, 1, 1)
        self.datetime = self.initial_time + run_length
        self.state_calls = []
        self.adjoint_step_calls = 0

    @property
    def state(self):
        self.state_calls.append(self.datetime)

    def adjoint_step(self):
        self.datetime -= self.dt
        self.adjoint_step_calls += 1


# ---------------------------------------------------------------------
# Tests for `run`
# ---------------------------------------------------------------------


def test_run():
    """Run advances the model the specified amount of time."""
    m = MockForwardModel(timedelta(seconds=1800))
    run(m, timedelta(hours=2))
    assert m.datetime == m.initial_time + timedelta(hours=2)
    assert m.step_calls == 4
    assert len(m.state_calls) == 0


def test_zero():
    """Calling run with run time of 0 doesn't advance the model."""
    m = MockForwardModel(timedelta(seconds=1800))
    run(m, timedelta(seconds=0))
    assert m.datetime == m.initial_time
    assert m.step_calls == 0
    assert len(m.state_calls) == 0


def test_run_no_multiple():
    """Calling run with 0 < time step < run time advances one step."""
    m = MockForwardModel(timedelta(seconds=1800))
    run(m, timedelta(seconds=1200))
    assert m.datetime == m.initial_time + m.dt
    assert m.step_calls == 1
    assert len(m.state_calls) == 0


# ---------------------------------------------------------------------
# Tests for `run_with_history`
# ---------------------------------------------------------------------


def test_run_with_history():
    m = MockForwardModel(timedelta(seconds=1800))
    run_time = timedelta(hours=3)
    expected_times = [m.datetime + n * m.dt for n in range(7)]
    hist = run_with_history(m, run_time)
    assert m.datetime == m.initial_time + run_time
    assert m.step_calls == 6
    assert list(hist.keys()) == expected_times


def test_run_with_history_save_interval_1_hour():
    m = MockForwardModel(timedelta(seconds=1800))
    run_time = timedelta(hours=3)
    save_interval = timedelta(hours=1)
    expected_times = [m.datetime + n * save_interval for n in range(4)]
    hist = run_with_history(m, run_time, save_interval=save_interval)
    assert m.datetime == m.initial_time + run_time
    assert m.step_calls == 6
    assert list(hist.keys()) == expected_times


def test_run_with_history_save_interval_incompatible():
    m = MockForwardModel(timedelta(seconds=1800))

    with pytest.raises(ValueError, match="multiple"):
        run_with_history(m, timedelta(hours=3), save_interval=timedelta(seconds=2700))


# ---------------------------------------------------------------------
# Tests for `run_with_snapshots`
# ---------------------------------------------------------------------


def test_run_with_snapshots():
    m = MockForwardModel(timedelta(seconds=1800))
    run_time = timedelta(hours=3)
    expected_times = [m.initial_time + n * m.dt for n in range(7)]
    snapshot_times = []

    for mdatetime in run_with_snapshots(m, run_time):
        snapshot_times.append(mdatetime)

    assert snapshot_times == expected_times
    assert m.datetime == m.initial_time + run_time
    assert m.step_calls == 6
    assert len(m.state_calls) == 0


def test_run_with_snapshots_with_interval():
    m = MockForwardModel(timedelta(seconds=1800))
    run_time = timedelta(hours=3)
    snapshot_interval = timedelta(hours=1)
    expected_times = [m.initial_time + n * 2 * m.dt for n in range(4)]
    snapshot_times = []

    for mdatetime in run_with_snapshots(
        m, run_time, snapshot_interval=snapshot_interval
    ):
        snapshot_times.append(mdatetime)

    assert snapshot_times == expected_times
    assert m.datetime == m.initial_time + run_time
    assert m.step_calls == 6
    assert len(m.state_calls) == 0


def test_run_with_snapshots_with_start():
    m = MockForwardModel(timedelta(seconds=1800))
    run_time = timedelta(hours=3)
    snapshot_start = m.dt
    expected_times = [m.initial_time + (n + 1) * m.dt for n in range(6)]
    snapshot_times = []

    for mdatetime in run_with_snapshots(m, run_time, snapshot_start=snapshot_start):
        snapshot_times.append(mdatetime)

    assert snapshot_times == expected_times
    assert m.datetime == m.initial_time + run_time
    assert m.step_calls == 6
    assert len(m.state_calls) == 0


def test_run_with_snapshots_with_incompatible_interval():
    m = MockForwardModel(timedelta(seconds=1800))

    with pytest.raises(ValueError, match="multiple"):
        gen = run_with_snapshots(
            m, timedelta(hours=3), snapshot_interval=timedelta(seconds=2700)
        )
        next(gen)


# ---------------------------------------------------------------------
# Tests for `run_adjoint`
# ---------------------------------------------------------------------


def test_run_adjoint():
    m = MockAdjointModel(timedelta(seconds=1800), run_length=timedelta(hours=3))
    run_adjoint(m, timedelta(hours=3))
    assert m.datetime == m.initial_time
    assert m.adjoint_step_calls == 6
    assert len(m.state_calls) == 0


def test_run_adjoint_with_snapshots():
    m = MockAdjointModel(timedelta(seconds=1800), run_length=timedelta(hours=3))
    expected_times = [m.datetime - n * m.dt for n in range(7)]
    snapshot_times = []

    for mdatetime in run_adjoint_with_snapshots(m, timedelta(hours=3)):
        snapshot_times.append(mdatetime)

    assert snapshot_times == expected_times
    assert m.datetime == m.initial_time
    assert m.adjoint_step_calls == 6


def test_run_adjoint_with_snapshots_with_interval():
    m = MockAdjointModel(timedelta(seconds=1800), run_length=timedelta(hours=3))
    expected_times = [m.datetime - n * 2 * m.dt for n in range(4)]
    snapshot_times = []

    for mdatetime in run_adjoint_with_snapshots(
        m, timedelta(hours=3), snapshot_interval=timedelta(hours=1)
    ):
        snapshot_times.append(mdatetime)

    assert snapshot_times == expected_times
    assert m.datetime == m.initial_time
    assert m.adjoint_step_calls == 6


def test_run_adjoint_with_snapshots_with_start():
    m = MockAdjointModel(timedelta(seconds=1800), run_length=timedelta(hours=3))
    expected_times = [m.datetime - (n + 1) * m.dt for n in range(6)]
    snapshot_times = []

    for mdatetime in run_adjoint_with_snapshots(
        m, timedelta(hours=3), snapshot_start=timedelta(seconds=1800)
    ):
        snapshot_times.append(mdatetime)

    assert snapshot_times == expected_times
    assert m.datetime == m.initial_time
    assert m.adjoint_step_calls == 6
