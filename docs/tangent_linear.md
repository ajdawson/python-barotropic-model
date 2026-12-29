# Tangent linear model

The tangent linear (TL) model (`barotropic.tangent_linear.Model`) is derived from the nonlinear model (`barotropic.model.Model`).
The tangent linear model describes the evolution of a perturbation to a model state, as opposed to the nonlinear model that describes the evolution of a full state.
In other words, the TL can answer the question: if I make a small perturbation to the model state at the initial time, how does it evolve over time?
As you may guess from the name, the TL is a linear approximation of this evolution, and its errors grow with both the perturbation size and the forecast lead time.

This derivation builds on [the nonlinear model description](model_description.md), which describes the model equation and details of its numerical solution.
Parts that are the same for the TL and nonlinear models are not repeated here.


## Method and conventions

The TL is derived by a manual line-by-line translation of the nonlinear code, rather than with an automatic differentiation tool.
The aim of this is to avoid hiding any details about the implementation.


### Line-by-line linearisation

We can write one time step of the nonlinear model as $`x_{k} = \mathcal{N}_k(x_{k-1})`$.
The TL step is its derivative (Jacobian) at the trajectory state $`\bar x_{k-1}`$:

```math
\delta x_{k} = \mathbf{M}_k\,\delta x_{k-1}, \qquad \mathbf{M}_k = \left.\frac{\partial\mathcal{N}_k}{\partial x}\right|_{\bar x_{k-1}} \textrm{.}
```

The time step is a sequence of statements, so by the chain rule the TL is obtained one statement at a time, where each statement $`y = N(x_1, x_2, \ldots)`$ becomes

```math
\delta y = \sum_i \frac{\partial N}{\partial x_i}\bigg|_{\text{trajectory}} \delta x_i \textrm{,}
```

with the partial derivatives evaluated on the trajectory.
Two cases cover the whole model:

- **Linear statements.** If $`N`$ is linear, its derivative is $`N`$ itself, so the TL statement is the same statement applied to the perturbation. This holds for the transforms, the damping and the leapfrog time step.
- **Products.** If $`y = a\,b`$ then $`\delta y = \bar a\,\delta b + \delta a\,\bar b`$ (the product rule), which needs the trajectory values $`\bar a`$ and $`\bar b`$.

### Naming

TL variables have the nonlinear variable's name with a `d` (for $`\delta`$) prefix: `vrt_spec` → `dvrt_spec`, `u_grid` → `du_grid`, `dudt` → `ddudt`, and so on.
Trajectory values are read from a `State` and written `traj.vrt_grid`, `traj.u_grid`, `traj.v_grid`.
In equations, a bar marks a trajectory value (for example $`\bar x`$, $`\bar\eta`$, $`\bar u`$), not a time-filtered value as in [the nonlinear model description](model_description.md#f-time-integration-and-the-time-filter).

### Active and passive variables

A variable is *active* if it depends on the perturbation and *passive* if it depends only on the trajectory or on constants.

- Active: `dvrt_spec` (both time levels), `dvrt_grid`, `du_grid`, `dv_grid`, `ddudt`, `ddvdt`, `ddvrtdt`.
- Passive: `traj.*`, `pv`, `sphere.coriolis`, the damping coefficients, the leapfrog time step, and the time filter coefficient.


## The nonlinear and TL steps side by side

| Label | Nonlinear (`model.Model.step`) | TL (`tangent_linear.Model.step`) | Comparison |
| ----- | ------------------------------ | -------------------------------- | ---------- |
| – | | `traj = trajectory[datetime]` | **New** |
| A | `pv = vrt_grid + coriolis` | `pv = traj.vrt_grid + coriolis` | **Different:** passive |
| B | `dudt = pv * v_grid` | `ddudt = dvrt_grid * traj.v_grid + pv * dv_grid` | **Different:** product rule |
| C | `dvdt = -pv * u_grid` | `ddvdt = -dvrt_grid * traj.u_grid - pv * du_grid` | **Different:** product rule |
| D | `dvrtdt, _ = uv_grid_to_vrtdiv_spec(dudt, dvdt)` | `ddvrtdt, _ = uv_grid_to_vrtdiv_spec(ddudt, ddvdt)` | Same |
| E | `damping.apply(vrt_spec[previous], dvrtdt, dt)` | `damping.apply(dvrt_spec[previous], ddvrtdt, dt)` | Same |
| F | `leapfrog(vrt_spec, dvrtdt, dt, e, step_controller)` | `leapfrog(dvrt_spec, ddvrtdt, dt, e, step_controller)` | Same |
| G | `vrt_grid = spec_to_grid(vrt_spec[future])` | `dvrt_grid = spec_to_grid(dvrt_spec[future])` | Same |
| H | `u_grid, v_grid = vrtdiv_spec_to_uv_grid(vrt_spec[future], 0)` | `du_grid, dv_grid = vrtdiv_spec_to_uv_grid(dvrt_spec[future], 0)` | Same |

The TL differs from the nonlinear model in three places: it reads the trajectory, A becomes passive, and B and C use the product rule.
Everything else is as in [the nonlinear model description](model_description.md#model-state-and-memory-layout).


## What changes

### Reading the trajectory

```python
traj = self.trajectory[self.datetime]
```

The TL step at time $`t`$ is linearised about the nonlinear state at time $`t`$, so it looks up the trajectory state for the current `datetime`.
See [trajectory requirements](#trajectory-requirements) for what the trajectory must contain.

### A: the absolute vorticity is passive

```python
pv[:] = traj.vrt_grid + sphere.coriolis
```

In the nonlinear model `pv` is $`\eta = \zeta + f`$, which depends on the state.
Its perturbation is $`\delta\eta = \delta\zeta + \delta f = \delta\zeta`$, because $`f`$ is fixed.
So the TL does not need a separate `dpv` variable: wherever $`\delta\eta`$ appears, the code uses `dvrt_grid` directly.

What the TL does need is the trajectory value $`\bar\eta`$, as a coefficient in the product rule for B and C.
That is what `pv` holds in the TL: the same name and the same formula as the nonlinear model, but computed from `traj.vrt_grid`, so it is passive.

### B and C: the product rule

Writing each variable as trajectory plus perturbation: $`\eta = \bar\eta + \delta\zeta`$, $`u = \bar u + \delta u`$, $`v = \bar v + \delta v`$, the nonlinear products in B and C expand to

```math
\eta v = \bar\eta\,\bar v + \bar\eta\,\delta v + \delta\zeta\,\bar v + \delta\zeta\,\delta v \textrm{,}
```

```math
-\eta u = -\bar\eta\,\bar u - \bar\eta\,\delta u - \delta\zeta\,\bar u - \delta\zeta\,\delta u \textrm{.}
```

The first term of each is the trajectory value, and the last is second order in the perturbation.
The TL keeps the terms that are first order:

```math
\delta(\eta v) = \delta\zeta\,\bar v + \bar\eta\,\delta v, \qquad
\delta(-\eta u) = -\delta\zeta\,\bar u - \bar\eta\,\delta u \textrm{,}
```

which in code is

```python
ddudt[:] =  dvrt_grid * traj.v_grid + pv * dv_grid
ddvdt[:] = -dvrt_grid * traj.u_grid - pv * du_grid
```

The dropped terms $`\delta\zeta\,\delta v`$ and $`-\delta\zeta\,\delta u`$ are the only difference between one TL step and the difference of two nonlinear steps.


## What stays the same

### D, G and H: the transforms

The spectral transforms are linear, so the derivative of each transform is the transform itself, and D, G and H are the same calls on the perturbation variables.
The divergence in H is still the constant `zero_spec` because the perturbation is also non-divergent.

### E: damping

The damped tendency $`\tilde g = (g - D_l\,x_p)/(1 + D_l\,\delta t)`$ is linear in both $`g`$ and $`x_p`$, with $`D_l`$ depending only on the wavenumber and $`\delta t`$ only on the time step.
So the TL of `damping.apply` is `damping.apply` on the perturbation:

```math
\delta\tilde g = (\delta g - D_l\,\delta x_p)/(1 + D_l\,\delta t) \textrm{.}
```

The TL damps perturbations at the same rate as the nonlinear model damps the full field.

### F: time integration and filter

The leapfrog step and the Robert–Asselin filter are linear combinations of time levels and the tendency, so the TL is `leapfrog` on the perturbation, including the first Euler step, the filter, and the two-slot memory layout.
The trajectory is not needed for these operations, so the filtered trajectory values never appear in the TL.

### The step controller, time and initialisation

The TL uses `StepController3Level` and chooses `dt` or `2 * dt` exactly as the nonlinear model does.
`initialize_spec` and `initialize_grid` use the same `from_vrt_spec` and `from_vrt_grid` functions, which are linear, so the TL initial perturbation is truncated and its grid fields are computed in the same way as for the nonlinear model.


## Trajectory requirements

The TL needs a trajectory state at the start of every step, at times $`0, \Delta t, \ldots, (N-1)\Delta t`$.
`integration.run_with_history(model, run_time)` with the default `save_interval` (one time step) gives exactly this, keyed by `datetime`.
If a state is missing, for example because a longer `save_interval` was used, the TL step fails with a `KeyError`.

**The TL is the exact derivative of the coded nonlinear step.**
The trajectory states are `State.from_spec(sphere, vrt_spec[current])`, which computes `vrt_grid`, `u_grid` and `v_grid` from the unfiltered current state with `spec_to_grid` and `vrtdiv_spec_to_uv_grid`.
These are exactly the grid fields the nonlinear model used in A, B and C at that time, because they were computed from the same spectral state by the same transforms in G and H (or in the initialisation).
So `traj.u_grid`, `traj.v_grid` and `pv` in the TL are the same values as `u_grid`, `v_grid` and `pv` in the nonlinear step, and the TL is the derivative of the nonlinear step as it is coded, not an approximation of it.

This relies on several things matching:

- The trajectory must hold the unfiltered state. A trajectory made of filtered states (or interpolated states) would linearise about a slightly different point.
- The TL must use the same time step, damping and time filter coefficient as the nonlinear run that produced the trajectory. The TL constructor takes these as separate arguments and does not check them against the trajectory.
- The TL `reference_datetime` must match the start of the trajectory, so that the keys line up.


## Note: the analytical TL equations give the same code

The TL here was derived from the code, line by line ("discretise, then linearise").
The other route is to linearise the continuous equation and then discretise it ("linearise, then discretise").
For this model the two routes give identical code.

Linearising $`\partial_t\zeta = -\nabla\cdot(\eta\,\mathbf{v})`$ about $`(\bar\zeta, \bar{\mathbf{v}})`$ gives the analytical TL equation

```math
\frac{\partial\,\delta\zeta}{\partial t} = -\nabla\cdot\bigl(\bar\eta\,\delta\mathbf{v} + \delta\zeta\,\bar{\mathbf{v}}\bigr),
\qquad \delta\mathbf{v} = \hat{\mathbf{r}}\times\nabla\delta\psi, \qquad \nabla^2\delta\psi = \delta\zeta \textrm{.}
```

The perturbation damping term is the same linear hyperdiffusion as in the nonlinear equation.

Solving this with the spectral transform method used for the nonlinear model:

1. Compute $`\delta\zeta`$, $`\delta u`$ and $`\delta v`$ on the grid from the spectral perturbation (G and H, and the initialisation).
2. Form the vector $`\bigl(\bar\eta\,\delta v + \delta\zeta\,\bar v,\; -\bar\eta\,\delta u - \delta\zeta\,\bar u\bigr)`$ pointwise on the grid (B and C).
3. Take its curl with the vector analysis (D).
4. Apply the implicit damping (E) and the leapfrog step with the time filter (F).

These are the same statements as the line-by-line TL.

The routes agree here because:

- The only nonlinearity is a pointwise product on the grid, and the product rule holds exactly for pointwise products of grid values, so linearising the discrete product gives the same thing as discretising the linearised product.
- Every other operation (the transforms, the damping, the time stepping and the time filter) is linear, and the same operation is used in both routes.

They would not agree in general.
For example, a time scheme or filter that depends nonlinearly on the state, flux limiters, or a semi-Lagrangian scheme all make the two routes differ, and only the line-by-line TL is then the exact derivative of the code.


## Testing

The TL is checked with a Taylor test in `tests/test_tangent_linear.py::test_tangent_linear_taylor_test`.
For an initial perturbation $`\lambda\,\delta x`$ it runs the nonlinear model from $`\bar x + \lambda\,\delta x`$ and the TL from $`\lambda\,\delta x`$ for 12 hours, and computes

```math
R(\lambda) = \frac{\lVert \mathcal{N}(\bar x + \lambda\,\delta x) - \mathcal{N}(\bar x) \rVert}{\lVert \mathbf{M}\,\lambda\,\delta x \rVert} \textrm{.}
```

If the TL is correct, $`R - 1 = O(\lambda)`$, because the difference between the nonlinear difference and the TL is second order.
The test checks that $`R`$ is within $`10^{-9}`$ of 1 at $`\lambda = 10^{-6}`$, and that $`|R - 1|`$ falls by roughly a factor of 10 for each factor of 10 in $`\lambda`$.

D, E, F, G and H are not tested separately for the TL, because they are the same code as in the nonlinear model.
