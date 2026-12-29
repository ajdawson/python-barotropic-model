# Model description

This document describes the nonlinear model (`barotropic.model.Model`) in detail, covering the equation it solves, and how that equation is discretised and solved numerically with the spectral transform method.
Additional documentation is provided for the [tangent linear](tangent_linear.md) and [adjoint](adjoint.md) models.


## The model equation

The model solves the barotropic vorticity equation:

```math
\frac{D \eta}{D t} = 0 \textrm{,}
```

where the absolute vorticity $`\eta = \zeta + f`$ is composed of the relative vorticity $`\zeta`$ and the Coriolis parameter $`f = 2\Omega\sin\theta`$, and $`\Omega`$ is the Earth's rotation rate.
Positions on a sphere of radius $`a`$ are given by latitude $`\theta`$ and longitude $`\lambda`$.
The horizontal velocity is $`\mathbf{v} = u \hat{\boldsymbol{\lambda}} + v \hat{\boldsymbol{\theta}}`$, where $`u`$ is the zonal (eastward) component and $`v`$ is the meridional (northward) component.
Expanding the material derivative, and noting that $`f`$ does not depend on time, gives:

```math
\frac{\partial \zeta}{\partial t} = -\mathbf{v} \cdot \nabla \eta \textrm{.}
```

We can rewrite the right hand side using the product rule for divergence, noting that the barotropic model assumes the flow is non-divergent ($`\nabla \cdot \mathbf{v} = 0`$):

```math
\nabla \cdot \left( \eta \mathbf{v} \right) = \mathbf{v} \cdot \nabla \eta + \eta \nabla \cdot \mathbf{v} \implies \mathbf{v} \cdot \nabla \eta = \nabla \cdot \left( \eta \mathbf{v} \right) \textrm{,}
```

leading us to

```math
\frac{\partial \zeta}{\partial t} = - \nabla \cdot \left( \eta \mathbf{v} \right) \textrm{.}
```

The divergence term can be rewritten in terms of curl.
The vector $`(\eta v, -\eta u)`$, with components in the (eastward, northward) order, is $`\eta \mathbf{v}`$ rotated by 90° clockwise (seen from above), $`\eta \mathbf{v} \times \hat{\mathbf{r}}`$, where $`\hat{\mathbf{r}}`$ is the outward unit vector.
Using the product rule for the divergence of a cross product, and $`\nabla \times \hat{\mathbf{r}} = 0`$, gives

```math
\frac{\partial \zeta}{\partial t} = - \nabla \cdot \left( \eta \mathbf{v} \right) = \hat{\mathbf{r}} \cdot \nabla \times \begin{pmatrix} \eta v \\ -\eta u \end{pmatrix} \textrm{.}
```

This form is convenient for numerical implementation, and is exactly what the code uses.


## Discretisation

The numerical scheme is a spectral transform method, where products are calculated in grid space, and derivatives and time stepping are calculated in spectral space.
The discretisation and numerical solution are the same as the GFDL barotropic model, see the [GFDL idealized models documentation](https://www.gfdl.noaa.gov/idealized-spectral-models-quickstart/) for additional background.


### Spectral representation and the grid

Vorticity is represented by its spherical harmonic coefficients up to a triangular truncation $`T`$:

```math
\zeta(\lambda, \theta) = \sum_{l=0}^{T}\sum_{m=-l}^{l} \zeta_{lm}\, Y_{lm}(\lambda, \theta) \textrm{.}
```

The model handles real-valued fields, so $`\zeta_{l,-m}`$ is determined by $`\zeta_{lm}`$ and only the coefficients with $`m \ge 0`$ are stored.
The $`m = 0`$ coefficients are real.
The transforms backend [SHTns](https://nschaeff.bitbucket.io/shtns/) is set up with orthonormal harmonics (`shtns.sht_orthonormal`), so $`\int |Y_{lm}|^2\,d\Omega = 1`$ on the unit sphere.

Grid fields live on a Gaussian grid with `nlat` latitudes (ordered north to south) and `nlon` equally spaced longitudes.
The model is typically set up with a quadratic grid (`nlon` $`\ge 3T + 1`$, `nlat` $`\ge (3T + 1)/2`$) where the product of two fields truncated at $`T`$ can be computed on the grid and analysed back to $`T`$ without aliasing.
This prevents aliasing when computing the quadratic products in the time step (B and C below).

`sphere.area_weights` holds the Gaussian quadrature weights times the longitude spacing, which sum to $`4\pi`$.
They integrate a grid field over the sphere exactly up to the truncation, and the analysis is a quadrature that uses them.


### The spectral transform method

Each operation is done where it is easiest:

- The Laplacian and its inverse are done in spectral space, where they are multiplications by a factor depending on $`l`$; the other derivatives are part of the vector transforms.
- Products are done on the grid, where they are pointwise.

The transforms between the two are methods of `Sphere`:

| Method | Operation | Symbol used in the documents |
| ------ | --------- | ---------------------------- |
| `spec_to_grid(x)` | scalar synthesis | $`\mathbf{S}`$ |
| `grid_to_spec(g)` | scalar analysis | $`\mathbf{A}_s`$ |
| `vrtdiv_spec_to_uv_grid(vrt, div)` | winds from vorticity and divergence | $`\mathbf{V}\,\Lambda_H`$ |
| `uv_grid_to_vrtdiv_spec(u, v)` | vorticity and divergence from winds | $`\Lambda_D\,\mathbf{A}_v`$ |

$`\mathbf{V}`$ and $`\mathbf{A}_v`$ are the SHTns vector synthesis and analysis (the two-argument forms of `synth` and `analys`), and $`\Lambda_D = -l(l+1)/a`$ and $`\Lambda_H = 1/\Lambda_D`$ (zero for $`l = 0`$) are diagonal factors in spectral space.
The analysis of a band-limited field followed by synthesis gives the field back exactly, and $`\mathbf{A}_v\mathbf{V}`$ is the identity (for $`l \ge 1`$).


## The time step, operation by operation

Calling the `Model.step` method advances the model by one time step.
The table below labels each statement that is part of the time step. These labels are referenced throughout the rest of the document, and are reused consistently in the tangent linear and adjoint documents.

| Label | Statement (in `model.Model.step`) |
| ----- | --------------------------------- |
| A | `pv = vrt_grid + coriolis` |
| B | `dudt = pv * v_grid` |
| C | `dvdt = -pv * u_grid` |
| D | `dvrtdt, _ = uv_grid_to_vrtdiv_spec(dudt, dvdt)` |
| E | `damping.apply(vrt_spec[previous], dvrtdt, dt)` |
| F | `leapfrog(vrt_spec, dvrtdt, dt, e, step_controller)` |
| G | `vrt_grid = spec_to_grid(vrt_spec[future])` |
| H | `u_grid, v_grid = vrtdiv_spec_to_uv_grid(vrt_spec[future], zero_spec)` |

These statements are followed by a call to `step_controller.advance()` and an increment of the model's time counter `datetime += self.dt`.


### A: absolute vorticity

```python
pv[:] = vrt_grid + sphere.coriolis
```

`vrt_grid` is the grid vorticity at the current time, computed by G at the end of the previous step (see [grid fields carried between steps](#grid-fields-carried-between-steps)).
`sphere.coriolis` is $`f = 2\Omega\sin\theta`$ on the grid.


### B and C: the products

```python
dudt[:] = pv * v_grid
dvdt[:] = -pv * u_grid
```

These are the components of $`(\eta v, -\eta u)`$, computed pointwise on the grid.
They are the only nonlinear operations in the model, and the only place where the TL model needs a real derivation.


### D: the vorticity tendency

```python
dvrtdt[:], _ = sphere.uv_grid_to_vrtdiv_spec(dudt, dvdt)
```

This takes the curl of $`(\eta v, -\eta u)`$, giving the spectral vorticity tendency $`g = \partial\zeta/\partial t = -\nabla\cdot(\eta\mathbf{v})`$.
The divergence output is not needed and is discarded.
The analysis also truncates the product back to $`T`$.


### E: spectral damping

```python
damping.apply(vrt_spec[previous], dvrtdt, dt)
```

An optional (but recommended) damping is applied in spectral space.
The model represents only scales down to the truncation $`T`$, but the products in B and C continually generate smaller scales.
In two-dimensional flow, enstrophy (squared vorticity) cascades towards small scales.
In the atmosphere it would continue to scales where viscosity removes it, but in the model it reaches the truncation limit and has nowhere to go, so it accumulates in the highest wavenumbers as grid-scale noise, which degrades the solution and can make it unstable.
The damping acts as a sink at the smallest resolved scales, standing in for the scales the model cannot represent.

Each spectral coefficient $`\zeta_{lm}`$ of total wavenumber $`l`$ is damped at a rate $`D_l`$, so the equation solved for each coefficient becomes

```math
\frac{\partial \zeta_{lm}}{\partial t} = g_{lm} - D_l\,\zeta_{lm}, \qquad
D_l = \nu\left(\frac{l(l+1)}{T(T+1)}\right)^{p} \textrm{,}
```

where $`g`$ is the tendency from section D above.
Because the spherical harmonics are eigenfunctions of the Laplacian with eigenvalue $`-l(l+1)/a^2`$, this is hyperdiffusion proportional to $`(-\nabla^2)^p`$, with $`p`$ given by `damping_order` (default 4, which is $`\nabla^8`$).
The rate is scaled so that it equals $`\nu`$ (`damping_coefficient`, default $`10^{-4}\ \mathrm{s}^{-1}`$) at the truncation limit $`l = T`$.

The high power makes the damping strongly scale-selective, with a rate roughly proportional to $`(l/T)^{2p}`$.
With the defaults, the e-folding time is about 2.8 hours at $`l = T`$, about 30 days at $`l = T/2`$, and about 20 years at $`l = T/4`$.
Grid-scale noise is removed within hours, while the large scales that carry the weather are almost untouched.
The $`l = 0`$ coefficient is not damped.

The damping does not change the state, it modifies the tendency `dvrtdt` in place before [F](#f-time-integration-and-the-time-filter) takes its step.
It replaces $`g`$ with

```math
\tilde g = (g - D_l\,x_p)/(1 + D_l\,\delta t) \textrm{,}
```

where $`x_p`$ is `vrt_spec[previous]` (the filtered value $`\bar x_p`$, see [F](#f-time-integration-and-the-time-filter)) and $`\delta t`$ is the `dt` passed in.
A step $`x_f = x_p + \delta t\,\tilde g`$ is then the same as $`x_f = x_p + \delta t\,(g - D_l\,x_f)`$, so the damping is evaluated implicitly at the new time level, which is stable for any damping rate.


### F: time integration and the time filter

```python
leapfrog(vrt_spec, dvrtdt, dt, time_filter_coefficient, step_controller)
```

Write $`\Delta t`$ for the model time step (`self.dt`); the `dt` passed to `damping.apply` and `leapfrog` is the length of the step, $`\Delta t`$ for the first step and $`2\Delta t`$ after.
Write $`x_p`$, $`x_c`$ and $`x_f`$ for the spectral vorticity at times $`t-\Delta t`$, $`t`$ and $`t+\Delta t`$, $`\tilde{g}`$ for the (damped) tendency computed from $`x_c`$, and $`e`$ for the time filter coefficient (default 0.04).

Every step after the first is a leapfrog step, a centred difference over $`2\Delta t`$, followed by a Robert–Asselin filter of the current time level:

```math
x_f = \bar x_p + 2\Delta t\, \tilde{g}, \qquad
\bar x_c = x_c + e\,\bigl(\bar x_p - 2x_c + x_f\bigr) \textrm{,}
```

where the bar marks filtered values.
The previous time level used in the leapfrog step and the filter is the *filtered* value $`\bar x_p`$, computed by the filter in the previous step, while the tendency is computed from the *unfiltered* $`x_c`$.

Once $`x_f`$ is known, the filter replaces $`x_c`$ with $`\bar x_c`$.
The bracket $`\bar x_p - 2x_c + x_f`$ is a second difference in time, so the filter applies a small amount of smoothing in time.
This has the effect of strongly damping the computational mode of the leapfrog scheme.

There is no previous time level at the start, so the first step is a forward Euler step over $`\Delta t`$:

```math
x_f = x_c + \Delta t\, \tilde{g}, \qquad
\bar x_c = x_c + e\,\bigl(x_c - 2x_c + x_f\bigr) = x_c + e\,\Delta t\, \tilde{g} \textrm{.}
```

The code uses the same filter formula as for leapfrog steps with $`x_p = x_c`$, so the initial state is also filtered.
The filtered initial state $`\bar x_c`$ is the previous time level for the second step.

The way the code fits three time levels into two storage slots is described in [storage of the time levels](#storage-of-the-time-levels).


### G and H: grid fields for the next step

```python
vrt_grid[:] = sphere.spec_to_grid(vrt_spec[future])
u_grid[:], v_grid[:] = sphere.vrtdiv_spec_to_uv_grid(vrt_spec[future], zero_spec)
```

These compute the vorticity and winds on the grid from the new, unfiltered state $`x_f`$.
They are not used in this step: they are kept for A, B and C in the next step.


## Model state and memory layout


### Storage of the time levels

`vrt_spec` has shape `(2, nspec)`: two storage slots for three time levels.
The step controller provides the indices `previous`, `current` and `future`, so two of the names always point at the same slot:

- **First step:** `previous == current`, and the `future` slot is the other one. Whatever is in the `future` slot is overwritten without being read.
- **Leapfrog steps:** `previous == future`. The previous time level is read, then overwritten by the future time level.

`leapfrog` has a separate branch for each case, ordered so that every value is read before it is overwritten:

```python
if previous == current:
    # first step
    x[future] = x[previous] + dt_s * dxdt
    x[current] += time_filter_coefficient * (x[previous] - 2 * x[current] + x[future])
else:
    # leapfrog step: x[future] and x[previous] are the same slot
    x[current] += time_filter_coefficient * (x[previous] - 2 * x[current])
    x[future] = x[previous] + dt_s * dxdt
    x[current] += time_filter_coefficient * x[future]
```

In the leapfrog branch the filter is split in two: the part that uses $`\bar x_p`$ is applied before the slot is overwritten, and the part that uses $`x_f`$ after.
The damping in E reads `vrt_spec[previous]` before F, while it still holds $`\bar x_p`$.

After the step, `current` holds the filtered value at the old current time and `future` holds the new unfiltered value.
`step_controller.advance()` then renames them so that the new value is `current` and the filtered value is `previous`.


### Step controller

`StepController3Level` starts at `(previous, current, future) = (0, 0, 1)`.
`advance()` sets `previous ← current`, `current ← future` and then `future ← previous`, so the new `future` is the old `current`.
The indices after $`k`$ advances are:

| Advances $k$ | `previous` | `current` | `future` |
| ------------ | ---------- | --------- | -------- |
| 0 | 0 | 0 | 1 |
| 1 | 0 | 1 | 0 |
| 2 | 1 | 0 | 1 |
| 3 | 0 | 1 | 0 |
| 4 | 1 | 0 | 1 |

After the first step the pattern repeats with period two: odd $`k`$ gives `(0, 1, 0)` and even $`k \ge 2`$ gives `(1, 0, 1)`.
Step $`k`$ of the model uses the indices after $`k - 1`$ advances.


### Grid fields carried between steps

A, B and C read `vrt_grid`, `u_grid` and `v_grid`, but these are computed at the *end* of the previous step (G and H), or by the initialisation before the first step, and kept in memory:

```text
initialize_spec:  vrt_spec[0] ──G,H──▶ vrt_grid, u_grid, v_grid ─┐
                                                                 │
step 1:           A,B,C read grid fields ◀───────────────────────┘
                  ... D, E, F ... G,H write grid fields ─┐
                                                         │
step 2:           A,B,C read grid fields ◀───────────────┘
                  ... D, E, F ... G,H write grid fields ─┐
                                                         ┆
step N (last):    A,B,C read grid fields ◀───────────────┘
                  ... D, E, F ... G,H write grid fields ──▶ not read by the model
```

The grid fields read in a step are those of the unfiltered state $`x_c`$ (`vrt_spec[current]` at the start of the step), never of a filtered value.
The grid fields written by the last step are not used by the model, but they match `state` (see [output](#output)).


### Other work arrays

`dudt`, `dvdt`, `dvrtdt` and `pv` are overwritten in every step before they are read, so they carry nothing from one step to the next.
They are allocated once in `__init__` so that the step does not allocate memory.
`zero_spec` is a constant zero spectral field used as the divergence in H.


## Initialisation and output


### Initialisation

`initialize_spec(vrt_spec)` uses `initialization.from_vrt_spec`:

```python
vrt_grid = sphere.spec_to_grid(vrt_spec)
u_grid, v_grid = sphere.vrtdiv_spec_to_uv_grid(vrt_spec, np.zeros_like(vrt_spec))
```

It stores the spectral state in `vrt_spec[current]` and computes the grid fields that step 1 reads, in the same way as G and H.

`initialize_grid(vrt_grid)` uses `initialization.from_vrt_grid`, which first computes `vrt_spec = sphere.grid_to_spec(vrt_grid)` and then does the same as `from_vrt_spec`.
The analysis truncates the input field at $`T`$, and the grid vorticity used by the model is the truncated field, not the input field.
A model can only be initialised once.


### Output

The `state` property returns `State.from_spec(sphere, vrt_spec[current])`, which computes the grid vorticity, the winds and the streamfunction ($`\psi = `$ `spec_to_grid(inverse_laplacian * vrt_spec)`) from the current spectral state.
After a step this is the newest, unfiltered, state $`x_f`$, and the grid fields are the same as the ones the model will use in the next step.

`integration.run_with_history` collects `model.state` at the initial time and every `save_interval`.
With the default `save_interval` (one time step) this is the trajectory needed by the TL and adjoint models.
