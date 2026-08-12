"""Tests for the leapfrog time step and its adjoint."""

from datetime import timedelta

import numpy as np

from barotropic.time_step import (
    StepController3Level,
    leapfrog,
    AdjointStepController,
    leapfrog_adjoint,
)

from helpers import norm, report_inner_product_error


def spectral_inner_product(x, y):
    """
    Euclidean inner product Re(sum(x * conj(y))).

    The leapfrog scheme acts on each coefficient independently, so its
    adjoint is the same under any diagonal weighting of the coefficients
    and the plain Euclidean product is sufficient here.

    """
    return np.sum(x * np.conj(y)).real


def test_adjoint_step_controller_retreat_inverts_advance():
    """Retreating reproduces the forward controller indices in reverse."""
    total_steps = 5
    sc_fwd = StepController3Level()
    forward_indices = [sc_fwd.indices]
    for _ in range(total_steps):
        sc_fwd.advance()
        forward_indices.append(sc_fwd.indices)

    sc_adj = AdjointStepController(total_steps)
    assert sc_adj.indices == forward_indices[-1]
    for expected in reversed(forward_indices[:-1]):
        sc_adj.retreat()
        assert sc_adj.indices == expected


def test_leapfrog_adjoint_euler():
    """
    Verify the adjoint of the forward Euler step (initial step).

    The forward Euler maps (x_in, dxdt) -> (x_c_out, x_f_out).
    The adjoint maps (adj_x_c_out, adj_x_f_out) -> (adj_x_in, adj_dxdt).

    Verify: <outputs, adj_forcing> = <inputs, adj_outputs>
    """
    rng = np.random.default_rng(42)
    n = 100
    dt = timedelta(seconds=1200)
    e = 0.04

    # Forward inputs
    x_in = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    dxdt = rng.standard_normal(n) + 1j * rng.standard_normal(n)

    # Run forward Euler (prev == curr == 0, fut == 1)
    sc_fwd = StepController3Level()
    x_fwd = np.zeros((2, n), dtype=np.complex128)
    x_fwd[0] = x_in.copy()
    leapfrog(x_fwd, dxdt, dt, e, sc_fwd)
    x_c_out = x_fwd[0].copy()  # filtered current
    x_f_out = x_fwd[1].copy()  # future

    # Adjoint forcing (random)
    adj_x_c_out = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    adj_x_f_out = rng.standard_normal(n) + 1j * rng.standard_normal(n)

    # Run adjoint Euler (retreat to prev == curr == 0, fut == 1)
    sc_adj = AdjointStepController(1)
    sc_adj.retreat()
    x_adj = np.zeros((2, n), dtype=np.complex128)
    x_adj[sc_adj.current] = adj_x_c_out.copy()
    x_adj[sc_adj.future] = adj_x_f_out.copy()
    adj_dxdt = np.zeros(n, dtype=np.complex128)
    leapfrog_adjoint(x_adj, adj_dxdt, dt, e, sc_adj)
    adj_x_in = x_adj[sc_adj.current].copy()

    # Inner product identity
    ip_left = spectral_inner_product(x_c_out, adj_x_c_out) + spectral_inner_product(
        x_f_out, adj_x_f_out
    )
    ip_right = spectral_inner_product(x_in, adj_x_in) + spectral_inner_product(
        dxdt, adj_dxdt
    )
    scale = max(
        norm(spectral_inner_product, x_c_out, x_f_out)
        * norm(spectral_inner_product, adj_x_c_out, adj_x_f_out),
        norm(spectral_inner_product, x_in, dxdt)
        * norm(spectral_inner_product, adj_x_in, adj_dxdt),
    )
    error = report_inner_product_error(ip_left, ip_right, scale)
    assert error < 1e-15


def test_leapfrog_adjoint_leapfrog():
    """
    Verify the adjoint of the leapfrog step (non-initial step).

    The leapfrog maps (x_p, x_c, dxdt) -> (x_c_out, x_f_out).
    The adjoint maps (adj_x_c_out, adj_x_f_out) -> (adj_x_p, adj_x_c, adj_dxdt).

    Verify: <outputs, adj_forcing> = <inputs, adj_outputs>
    """
    rng = np.random.default_rng(99)
    n = 100
    dt = timedelta(seconds=2400)  # 2*dt for leapfrog
    e = 0.04

    # Forward inputs (prev != curr)
    x_p = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    x_c = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    dxdt = rng.standard_normal(n) + 1j * rng.standard_normal(n)

    # Run forward leapfrog (prev=0, curr=1, fut=0 after one advance)
    sc_fwd = StepController3Level()
    sc_fwd.advance()  # now prev=0, curr=1, fut=0
    x_fwd = np.zeros((2, n), dtype=np.complex128)
    x_fwd[0] = x_p.copy()  # previous slot
    x_fwd[1] = x_c.copy()  # current slot
    leapfrog(x_fwd, dxdt, dt, e, sc_fwd)
    x_c_out = x_fwd[1].copy()  # filtered current (slot 1)
    x_f_out = x_fwd[0].copy()  # future (slot 0)

    # Adjoint forcing (random)
    adj_x_c_out = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    adj_x_f_out = rng.standard_normal(n) + 1j * rng.standard_normal(n)

    # Run adjoint leapfrog (retreat to prev=0, curr=1, fut=0)
    sc_adj = AdjointStepController(2)
    sc_adj.retreat()
    x_adj = np.zeros((2, n), dtype=np.complex128)
    x_adj[sc_adj.current] = adj_x_c_out.copy()
    x_adj[sc_adj.future] = adj_x_f_out.copy()
    adj_dxdt = np.zeros(n, dtype=np.complex128)
    leapfrog_adjoint(x_adj, adj_dxdt, dt, e, sc_adj)
    adj_x_c = x_adj[sc_adj.current].copy()
    adj_x_p = x_adj[sc_adj.previous].copy()

    # Inner product identity
    ip_left = spectral_inner_product(x_c_out, adj_x_c_out) + spectral_inner_product(
        x_f_out, adj_x_f_out
    )
    ip_right = (
        spectral_inner_product(x_p, adj_x_p)
        + spectral_inner_product(x_c, adj_x_c)
        + spectral_inner_product(dxdt, adj_dxdt)
    )

    scale = max(
        norm(spectral_inner_product, x_c_out, x_f_out)
        * norm(spectral_inner_product, adj_x_c_out, adj_x_f_out),
        norm(spectral_inner_product, x_p, x_c, dxdt)
        * norm(spectral_inner_product, adj_x_p, adj_x_c, adj_dxdt),
    )
    error = report_inner_product_error(ip_left, ip_right, scale)
    assert error < 1e-15
