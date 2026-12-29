# Adjoint model

The adjoint model (`barotropic.adjoint.Model`) is derived from the tangent linear (TL) model (`barotropic.tangent_linear.Model`).
The TL answers a forward question: if I perturb the initial state, how does the forecast change?
The adjoint answers the reverse question: given some measure of the forecast, such as a forecast error, how sensitive is it to each part of the initial state?
It runs backwards in time, carrying that sensitivity (a gradient) from the final time to the initial time.
One adjoint run gives the sensitivity to every initial value at once, where the TL would need a separate run for each perturbation.

This document goes through every part of the adjoint model and shows how it is obtained from the TL model.
It covers the time step, the time stepping helpers, the damping, the spectral transforms, and the initialisation and forcing of the adjoint model.

This document builds upon both the [tangent linear](tangent_linear.md) and [nonlinear](model_description.md) model documentation, including referencing terms only defined in those other documents.


## Method and conventions

The adjoint is derived using a line-by-line translation of the tangent linear, done manually.
The manual method was preferred for the adjoint for the same reason it was used for the TL model: it avoids hiding any of the details behind an automatic differentiation framework.

Variable names in the equations match the names used in the code.
TL variables have a `d` prefix (perturbations, e.g. `dvrt_grid`, `ddudt`), and the matching adjoint variables add an `adj_` prefix (e.g. `adj_dvrt_grid`, `adj_ddudt`).
Trajectory (linearisation state) fields are written `traj.u_grid`, `traj.v_grid`, `traj.vrt_grid` as in the TL model.


## Overview

One step of the TL model is a sequence of linear operations, labelled A to H as in [the nonlinear model description](model_description.md#the-time-step-operation-by-operation) and the `adjoint_step` docstring:

| Label | TL statement (in `tangent_linear.Model.step`) | Kind of operation |
| ----- | --------------------------------------------- | ----------------- |
| A | `pv = traj.vrt_grid + coriolis` | trajectory only (passive) |
| B | `ddudt = dvrt_grid * traj.v_grid + pv * dv_grid` | pointwise products in grid space |
| C | `ddvdt = -dvrt_grid * traj.u_grid - pv * du_grid` | pointwise products in grid space |
| D | `ddvrtdt, _ = uv_grid_to_vrtdiv_spec(ddudt, ddvdt)` | vector spectral analysis |
| E | `damping.apply(dvrt_spec[previous], ddvrtdt, dt)` | diagonal in spectral space |
| F | `leapfrog(dvrt_spec, ddvrtdt, dt, e, step_controller)` | time integration and time filter |
| G | `dvrt_grid = spec_to_grid(dvrt_spec[future])` | scalar spectral synthesis |
| H | `du_grid, dv_grid = vrtdiv_spec_to_uv_grid(dvrt_spec[future], 0)` | vector spectral synthesis |

followed by `step_controller.advance()` and `datetime += self.dt`.

Writing the step as a product of linear operators applied right to left,

```math
\mathbf{M} = \mathbf{H} \mathbf{G} \mathbf{F} \mathbf{E} \mathbf{D} \mathbf{C} \mathbf{B} \textrm{,}
```

the adjoint of a product is the product of the adjoints in reverse order:

```math
\mathbf{M}^* = \mathbf{B}^* \mathbf{C}^* \mathbf{D}^* \mathbf{E}^* \mathbf{F}^* \mathbf{G}^* \mathbf{H}^* \textrm{.}
```

Read right to left, this means `adjoint_step` applies $`\mathbf{H}^*`$ first and $`\mathbf{B}^*`$ last.
It also undoes the bookkeeping at the end of the TL step first: `datetime -= self.dt` and `step_controller.retreat()` come at the start of `adjoint_step`.
A has no adjoint (see [A: the absolute vorticity](#a-the-absolute-vorticity)).


## Rules for deriving the adjoint

### Active and passive variables

Only the active variables of the TL (listed in [the TL document](tangent_linear.md#active-and-passive-variables)) have adjoints.
Passive variables act as fixed coefficients in the linear operators.
In the adjoint they are used exactly as they are in the TL, so the adjoint model recomputes `pv` from the trajectory at the same time as the TL step does.

### Inner products

An adjoint is always defined with respect to inner products: $`\mathbf{L}^*`$ is the adjoint of $`\mathbf{L}`$ if

```math
\langle \mathbf{L}\,x,\; y \rangle_Y = \langle x,\; \mathbf{L}^*\, y \rangle_X \textrm{,}
```

for all $`x`$ and $`y`$.
The model uses two inner products, both defined on `Sphere`:

- Grid space (`grid_inner_product`): $`\langle f, g \rangle_{\mathrm{G}} = \sum_{ij} w_{ij}\, f_{ij}\, g_{ij}`$, where $`w_{ij}`$ are the area weights (`sphere.area_weights`). For a pair of fields such as $`(u, v)`$ the inner product is the sum over both components.
- Spectral space (`spectral_inner_product`): $`\langle x, y \rangle_{\mathrm{S}} = \mathrm{Re} \sum_k \mu_k\, x_k\, \overline{y_k}`$, where $`\mu_k = 1`$ for $`m = 0`$ and $`\mu_k = 2`$ for $`m > 0`$, because each stored $`m > 0`$ coefficient stands for both the $`+m`$ and $`-m`$ modes.

Both are the $`L^2`$ inner product of fields on the unit sphere, and by Parseval's relation they agree for fields that are related by the transforms.

The matrix transposes used throughout this document give the adjoint with respect to these inner products, and not only with respect to the plain dot product, because every operator in the model falls into one of three groups:

1. Pointwise multiplication in grid space by a real field, for example `traj.v_grid` or `pv`. This is self-adjoint under the grid inner product, because the multiplier and the area weights are both applied pointwise and commute.
2. Multiplication in spectral space by a real diagonal, for example the damping coefficients, the Laplacian and the time step. This is self-adjoint under the spectral inner product, because the diagonal is real (the damping coefficients and `sphere.laplacian` are stored as complex arrays, but their values are real, so no conjugation is needed).
3. The spectral transforms. Their adjoints are described in [adjoints of the spectral transforms](#adjoints-of-the-spectral-transforms) and are implemented as `Sphere.*_adjoint` methods.

When an operator maps several variables to several variables, it is a block matrix of operators from these groups.
Its adjoint is the block transpose with each block replaced by its own adjoint.
For blocks in groups 1 and 2 the adjoint of a block is the block itself, so the plain transpose is the answer.

### From matrices to code

Each line of TL code can be written as a matrix acting on all the variables it touches, with every other variable left unchanged.
Transposing that matrix gives three common patterns:

**Overwrite.** The TL statement `y = a * x` replaces the old value of `y`:

```math
\begin{pmatrix} x \\ y \end{pmatrix}_{\mathrm{new}}
=
\begin{pmatrix} 1 & 0 \\ a & 0 \end{pmatrix}
\begin{pmatrix} x \\ y \end{pmatrix}
\quad\Longrightarrow\quad
\begin{pmatrix} \mathrm{adj\_x} \\ \mathrm{adj\_y} \end{pmatrix}_{\mathrm{new}}
=
\begin{pmatrix} 1 & a \\ 0 & 0 \end{pmatrix}
\begin{pmatrix} \mathrm{adj\_x} \\ \mathrm{adj\_y} \end{pmatrix} \textrm{,}
```

```python
adj_x += a * adj_y
adj_y = 0
```

The adjoint of an input that is read is *accumulated* (`+=`), because the input may also be used elsewhere.
The adjoint of a variable that is overwritten is *reset to zero* after it has been used, because the old value of `y` does not affect anything after the overwrite.

**Increment.** The TL statement `y += a * x` keeps the old value of `y`:

```math
\begin{pmatrix} 1 & 0 \\ a & 1 \end{pmatrix}
\quad\Longrightarrow\quad
\begin{pmatrix} 1 & a \\ 0 & 1 \end{pmatrix} \textrm{,}
```

```python
adj_x += a * adj_y   # adj_y is unchanged
```

**Scale in place.** The TL statement `x *= a` is a $`1 \times 1`$ matrix and its adjoint is `adj_x *= a`.

**Delayed reset.** The code rarely writes `adj_y = 0` explicitly.
If an adjoint variable is reset to zero and the next statement that writes to it is an accumulation, the two can be combined into a single assignment: `adj_y = 0` followed by `adj_y += expr` is just `adj_y = expr`.
This is why several adjoint statements in the code use `=` (actually `[:] =`) where the rules above say `+=`.
Each case is pointed out below, and summarised in [the table of adjoint work arrays](#summary-of-the-adjoint-work-arrays).

**Order of in-place updates.** When a TL operation updates several arrays in place, the transposed matrix still needs the *old* adjoint values on its right-hand side.
The adjoint statements must be ordered so that each statement reads values that have not yet been updated.
This matters for E* and F*.


## Consequences of the memory layout

Two features of the memory layout, shared with the nonlinear model, mean the adjoint is more than "transpose each line in reverse".
Both are described for the forward models in [the nonlinear model document](model_description.md#model-state-and-memory-layout); this section covers what they mean for the adjoint.

### Two time levels in three roles

`dvrt_spec` has two storage slots, but each step involves three time levels, $`x_p`$, $`x_c`$ and $`x_f`$ (see [storage of the time levels](model_description.md#storage-of-the-time-levels)).
So a slot holds different time levels at different points in the step:

- Leapfrog step: the shared `previous`/`future` slot holds $`x_p`$ until F overwrites it with $`x_f`$.
- Euler step: `previous` and `current` are the same slot, holding $`x_c`$. The `future` slot holds an old value $`x_{\mathrm{old}}`$ that is overwritten without being read.

In the forward models this is harmless, because `leapfrog` reads every value before overwriting it.
The adjoint rules in [from matrices to code](#from-matrices-to-code) apply to arrays, though, and not to time levels.
An adjoint slot holds the adjoint of whatever the TL slot holds at the matching point in the code, so as the adjoint runs backwards through F, the meaning of each slot changes in the reverse direction:

| Step | Slot | TL, F: before → after | Adjoint, F*: before → after |
| ---- | ---- | --------------------- | --------------------------- |
| Leapfrog | `previous` = `future` | $`x_p`$ → $`x_f`$ | adj $`x_f`$ → adj $`x_p`$ |
| Leapfrog | `current` | $`x_c`$ → $`x_c'`$ | adj $`x_c'`$ → adj $`x_c`$ |
| Euler | `previous` = `current` | $`x_c`$ → $`x_c'`$ | adj $`x_c'`$ → adj $`x_c`$ |
| Euler | `future` | $`x_{\mathrm{old}}`$ → $`x_f`$ | adj $`x_f`$ → 0 |

This has three consequences, handled in F* and E*:

1. **Leapfrog:** F* must turn adj $`x_f`$ into adj $`x_p`$ in place, in the same slot.
2. **Euler:** $`x_p`$ and $`x_c`$ are one value used in two places (the time step and the filter), so its adjoint is the *sum* of the two contributions. $`x_{\mathrm{old}}`$ never affects the result, so its adjoint is *zero*. Treating the three time levels as separate variables, as in the leapfrog case, would get both of these wrong.
3. **E\*** comes after F* and reads `adj_dvrt_spec[previous]`. It relies on F* having already put adj $`x_p`$ in that slot (or adj $`x_c`$ in the Euler step).

How the slots change roles *between* adjoint steps is described in [what the two adjoint slots hold](#what-the-two-adjoint-slots-hold).

### Grid fields carried between steps

B and C read `dvrt_grid`, `du_grid` and `dv_grid`, which were computed by G and H at the end of the previous step, or by the initialisation before the first step (see [grid fields carried between steps](model_description.md#grid-fields-carried-between-steps)).

In the adjoint the arrows of that data flow reverse.
Adjoint step $`k`$ (the adjoint of TL step $`k`$) ends with B*/C*, which compute `adj_dvrt_grid`, `adj_du_grid` and `adj_dv_grid`.
These are the adjoints of the grid fields that TL step $`k`$ read, which TL step $`k-1`$ wrote.
So they are kept in memory and used by H*/G* at the *start* of adjoint step $`k-1`$.

This explains three features of `adjoint.Model`:

1. H* and G* come first in `adjoint_step`, and they read adjoint grid fields left over from the previous adjoint step.
2. `adj_dvrt_grid`, `adj_du_grid` and `adj_dv_grid` are initialised to zero in `__init__`. The grid fields written by the last TL step are never read, so their adjoints are zero at the start of the backward integration.
3. After the last adjoint step there is an extra fold-in, because the grid fields read by TL step 1 were written by the initialisation and not by a TL step (see [the fold-in at time 0](#fold-in-at-time-0)).


## Reversing time and the step indices

### Step controller

The forward models use `StepController3Level`, whose indices after $`k`$ advances are `(0, 0, 1)` for $`k = 0`$, `(0, 1, 0)` for odd $`k`$ and `(1, 0, 1)` for even $`k \ge 2`$ (see the table in [step controller](model_description.md#step-controller)).
TL step $`k`$ uses the indices *before* its advance, which are the indices after $`k-1`$ advances.
The adjoint must use the same indices for the adjoint of step $`k`$:

- `AdjointStepController(N)` starts with the indices after $`N`$ advances, based on whether $`N`$ is odd or even. These are the indices the TL model has when it finishes, so `adj_dvrt_spec[current]` is the slot holding the final TL state.
- `retreat()` undoes one `advance()`. It decreases `step` and sets `current, future = previous, current`. Then `previous = future` for a leapfrog step, or `previous = current` if the step being reversed is the first (Euler) step (`step == 0`). Check against the forward indices: retreating from `(1, 0, 1)` gives `(0, 1, 0)`, retreating from `(0, 1, 0)` with `step` becoming $`\ge 1`$ gives `(1, 0, 1)`, and retreating with `step` becoming 0 gives `(0, 0, 1)`.

The TL step advances at its end, so the adjoint step retreats at its start.
After `retreat()`, `previous, current, future` are exactly the indices used by the TL step being reversed, so each adjoint statement can use the same index names as the TL statement it comes from.
The time step length is chosen the same way as in the TL: `dt` for the Euler step (`previous == current`) and `2 * dt` for leapfrog steps.

### Time and the trajectory

TL step $`k`$ reads the trajectory at time $`(k-1)\Delta t`$, before incrementing `datetime`.
The adjoint decrements `datetime` first and then reads `self.trajectory[self.datetime]`, so it uses the same trajectory state, and therefore the same `pv`, as the TL step it reverses.
The adjoint model starts at `start_time` $`= N\Delta t`$ and refuses to step once `datetime` reaches `reference_datetime`.

### What the two adjoint slots hold

At the end of adjoint step $`k`$, `adj_dvrt_spec[current]` and `adj_dvrt_spec[previous]` hold the adjoints of the inputs $`x_c`$ and $`x_p`$ of TL step $`k`$ (when the two are different slots).
In TL step $`k-1`$ these same values were outputs: $`x_c`$ of step $`k`$ is the unfiltered future state $`x_f`$ of step $`k-1`$, and $`x_p`$ of step $`k`$ is the filtered current state of step $`k-1`$.
After the next `retreat()`, the slot that was `current` becomes `future` and the slot that was `previous` becomes `current`, so the values are in the right places for F* of step $`k-1`$.
The contribution through the grid fields that TL step $`k-1`$ computed from $`x_c`$ of step $`k`$ is not yet included: it is held in `adj_dvrt_grid`, `adj_du_grid` and `adj_dv_grid`, and is only added to the spectral slot by H*/G* at the start of adjoint step $`k-1`$ (see [grid fields carried between steps](#grid-fields-carried-between-steps)).
The `state` property therefore returns `adj_dvrt_spec[current]` plus the result of applying H* and G* to the adjoint grid fields, without changing any of the arrays.
This is the complete adjoint of the unfiltered state at the current time.


## The adjoint step, operator by operator

The sections follow the order of `adjoint_step`.

### H*: adjoint of the wind diagnosis

TL:

```python
du_grid[:], dv_grid[:] = sphere.vrtdiv_spec_to_uv_grid(dvrt_spec[future], zero_spec)
```

The adjoint uses `Sphere.vrtdiv_spec_to_uv_grid_adjoint` (see [adjoints of the spectral transforms](#adjoints-of-the-spectral-transforms)):

```python
adj_vrt_from_uv, _ = sphere.vrtdiv_spec_to_uv_grid_adjoint(adj_du_grid, adj_dv_grid)
```

- The divergence input is the passive constant `zero_spec`, so the second output, the adjoint of the divergence, is discarded.
- H overwrites `du_grid` and `dv_grid`, so their adjoints should be reset to zero after this. The code does not do this explicitly: B*/C* later *assign* to `adj_du_grid` and `adj_dv_grid`, which is the delayed reset.

### G*: adjoint of the vorticity synthesis

TL:

```python
dvrt_grid[:] = sphere.spec_to_grid(dvrt_spec[future])
```

The adjoint uses `Sphere.spec_to_grid_adjoint` (see [adjoints of the spectral transforms](#adjoints-of-the-spectral-transforms)):

```python
adj_vrt_from_grid = sphere.spec_to_grid_adjoint(adj_dvrt_grid)
```

G overwrites `dvrt_grid`, so `adj_dvrt_grid` should be reset to zero. As with H*, the reset is done by the assignment in B*/C*.

Both G and H read `dvrt_spec[future]`, so both adjoint contributions are *accumulated* into `adj_dvrt_spec[future]`:

```python
adj_dvrt_spec[future] += adj_vrt_from_uv + adj_vrt_from_grid
```

The `+=` matters.
Before this line, `adj_dvrt_spec[future]` already holds the adjoint of the TL state at the future time with respect to everything that happens after this step: its use as $x_c$ in the next step, and any forcing added by `initialize_*` or `add_forcing`.
G and H are additional uses of the same TL value, so their adjoints are added on.

### F*: adjoint of the leapfrog step and time filter

This is the most involved operator, because of the Robert–Asselin filter and the two-slot storage.
Write $`x_p`$, $`x_c`$ for the TL state at the previous and current time (inputs), $`g`$ for `ddvrtdt`, $`e`$ for the filter coefficient, and $`\delta t`$ for the `dt` passed to `leapfrog` ($`\Delta t`$ for the Euler step, $`2\Delta t`$ for leapfrog steps).
The outputs are the new state $`x_f`$ and the filtered current state $`x_c'`$.

As described in [time integration and the time filter](model_description.md#f-time-integration-and-the-time-filter) (where the filtered value is written $`\bar x_c`$), the TL step computes

```math
x_f = x_p + \delta t\, g, \qquad
x_c' = x_c + e\,(x_p - 2x_c + x_f) \textrm{.}
```

Substituting $`x_f`$ into the filter gives each output in terms of the inputs:

```math
x_c' = (1 - 2e)\,x_c + 2e\,x_p + e\,\delta t\, g \textrm{.}
```

The leapfrog acts independently on each spectral coefficient with real coefficients, so the plain transpose is the adjoint (group 2 above).

#### Leapfrog steps (`previous == future`)

The TL code is

```python
x[current] += e * (x[previous] - 2 * x[current])
x[future] = x[previous] + dt_s * dxdt   # same slot as x[previous]
x[current] += e * x[future]
```

As a matrix, from the inputs $`(x_p, x_c, g)`$ to the outputs $`(x_f, x_c')`$:

```math
\begin{pmatrix} x_f \\ x_c' \end{pmatrix}
=
\begin{pmatrix}
  1  & 0      & \delta t \\
  2e & 1 - 2e & e\,\delta t
\end{pmatrix}
\begin{pmatrix} x_p \\ x_c \\ g \end{pmatrix} \textrm{.}
```

The transpose is

```math
\begin{pmatrix} \mathrm{adj\_}x_p \\ \mathrm{adj\_}x_c \\ \mathrm{adj\_}g \end{pmatrix}
=
\begin{pmatrix}
  1        & 2e \\
  0        & 1 - 2e \\
  \delta t & e\,\delta t
\end{pmatrix}
\begin{pmatrix} \mathrm{adj\_}x_f \\ \mathrm{adj\_}x_c' \end{pmatrix} \textrm{.}
```

On entry to `leapfrog_adjoint`, `x[future]` holds $`\mathrm{adj\_}x_f`$ and `x[current]` holds $`\mathrm{adj\_}x_c'`$.
On exit the same slots must hold $`\mathrm{adj\_}x_p`$ (in `x[previous]`, which is `x[future]`) and $`\mathrm{adj\_}x_c`$ (in `x[current]`).
Because $`x_f`$ overwrote $`x_p`$ in the TL, the adjoint slot changes meaning from $`\mathrm{adj\_}x_f`$ to $`\mathrm{adj\_}x_p`$.
The code is:

```python
dxdt[:] = e * dt_s * x[current] + dt_s * x[future]   # adj_g
x[future] += 2 * e * x[current]                      # adj_x_p = adj_x_f + 2e adj_x_c'
x[current] *= 1 - 2 * e                              # adj_x_c = (1 - 2e) adj_x_c'
```

The order matters: `adj_g` is computed first because it needs both old values, and `x[current]` is scaled last because the line before needs its old value.

`dxdt` (i.e. `adj_ddvrtdt`) is *assigned* rather than accumulated.
The TL only reads `ddvrtdt` here, so the rule says `+=`.
But D overwrites `ddvrtdt` in every TL step, so after D* in the previous adjoint step `adj_ddvrtdt` is logically zero, and the assignment is the delayed reset.

#### First step (`previous == current`)

The TL code is

```python
x[future] = x[previous] + dt_s * dxdt   # previous is the same slot as current
x[current] += e * (x[previous] - 2 * x[current] + x[future])
```

Here $`x_p`$ and $`x_c`$ are the same variable, so call it $`x_c`$.
The `future` slot holds an old value $`x_{\mathrm{old}}`$ that is overwritten without being read.
Substituting gives $`x_c' = x_c + e\,(x_f - x_c) = x_c + e\,\delta t\, g`$, and the matrix from $`(x_c, x_{\mathrm{old}}, g)`$ to $`(x_f, x_c')`$ is

```math
\begin{pmatrix} x_f \\ x_c' \end{pmatrix}
=
\begin{pmatrix}
  1 & 0 & \delta t \\
  1 & 0 & e\,\delta t
\end{pmatrix}
\begin{pmatrix} x_c \\ x_{\mathrm{old}} \\ g \end{pmatrix}
\quad\Longrightarrow\quad
\begin{pmatrix} \mathrm{adj\_}x_c \\ \mathrm{adj\_}x_{\mathrm{old}} \\ \mathrm{adj\_}g \end{pmatrix}
=
\begin{pmatrix}
  1        & 1 \\
  0        & 0 \\
  \delta t & e\,\delta t
\end{pmatrix}
\begin{pmatrix} \mathrm{adj\_}x_f \\ \mathrm{adj\_}x_c' \end{pmatrix} \textrm{.}
```

The code reuses the three leapfrog lines and then adds a correction:

```python
dxdt[:] = e * dt_s * x[current] + dt_s * x[future]   # adj_g, same as leapfrog
x[future] += 2 * e * x[current]                      # adjoint of x_p, if it were separate
x[current] *= 1 - 2 * e                              # adjoint of x_c, if it were separate
x[current] += x[future]                              # x_p and x_c are the same slot: add
x[future] = 0                                        # x_old was overwritten: zero
```

The first three lines treat $`x_p`$ and $`x_c`$ as if they were separate, using the general matrix.
Because they are the same variable, its adjoint is the sum of the two: $`(1 - 2e)\,\mathrm{adj\_}x_c' + \mathrm{adj\_}x_f + 2e\,\mathrm{adj\_}x_c' = \mathrm{adj\_}x_f + \mathrm{adj\_}x_c'`$, matching the transpose above.
The `future` slot's old value had no effect on the output, so its adjoint is zero.

#### Cross-check by reversing statements

The leapfrog adjoint can also be derived by applying the [rules](#from-matrices-to-code) to the three TL statements in reverse order, keeping track of slots instead of time levels.
Let `s` be the shared `previous`/`future` slot and `c` the `current` slot, and let $`a_s`$, $`a_c`$, $`a_g`$ be the adjoint values.

1. `x[c] += e * x[s]` (increment): $`a_s \mathrel{+}= e\, a_c`$.
2. `x[s] = x[s] + dt * g`, which is `x[s] += dt * g` (increment): $`a_g \mathrel{+}= \delta t\, a_s`$.
3. `x[c] = (1 - 2e) * x[c] + e * x[s]` (scale and increment): $`a_s \mathrel{+}= e\, a_c`$, then $`a_c \mathrel{*}= (1 - 2e)`$.

Starting from $`a_g = 0`$, this gives $`a_g = \delta t\,(a_s + e\,a_c) = \delta t\, a_s + e\,\delta t\, a_c$ and $a_s \to a_s + 2e\, a_c`$, the same as the matrix derivation.
Here the change of meaning of slot `s` happens without any special treatment.

### E*: adjoint of the spectral damping

TL (`SpectralDamping.apply`), applied before F, with $`D_l`$ the damping rate and $`c_l = 1/(1 + D_l\,\delta t)`$ (written $`D`$ and $`c`$ below, dropping the subscript):

```python
ddvrtdt[:] = c * (ddvrtdt - D * dvrt_spec[previous])
```

This reads $`x_p`$ = `dvrt_spec[previous]` and updates $`g`$ = `ddvrtdt` in place.
For each coefficient, as a matrix on $`(x_p, g)`$:

```math
\begin{pmatrix} x_p \\ g \end{pmatrix}_{\mathrm{new}}
=
\begin{pmatrix} 1 & 0 \\ -c\,D & c \end{pmatrix}
\begin{pmatrix} x_p \\ g \end{pmatrix}
\quad\Longrightarrow\quad
\begin{pmatrix} \mathrm{adj\_}x_p \\ \mathrm{adj\_}g \end{pmatrix}_{\mathrm{new}}
=
\begin{pmatrix} 1 & -c\,D \\ 0 & c \end{pmatrix}
\begin{pmatrix} \mathrm{adj\_}x_p \\ \mathrm{adj\_}g \end{pmatrix} \textrm{.}
```

$`c`$ and $`D`$ are real and diagonal in spectral space, so the transpose is the adjoint.
In `SpectralDamping.apply_adjoint`:

```python
adj_spectral_field[:] -= coeff * self.damping * adj_spectral_field_tendency
adj_spectral_field_tendency[:] = coeff * adj_spectral_field_tendency
```

The update of $`\mathrm{adj\_}x_p`$ comes first because it needs the old $`\mathrm{adj\_}g`$.
The update is `-=` (an accumulation): $`x_p`$ is also used by F, so its adjoint already holds the contribution from F*.

`adjoint_step` calls this with `adj_dvrt_spec[previous]`.
E comes before F in the TL, so E* comes after F*, and by then the slot `previous` holds $`\mathrm{adj\_}x_p`$:

- Leapfrog: F* has just turned the shared slot from $`\mathrm{adj\_}x_f`$ into $`\mathrm{adj\_}x_p`$.
- Euler: `previous` is the `current` slot, which now holds the adjoint of $`x_c`$ (which is $`x_p`$).

E* uses the same `dt` as E, so `coeff` is the same.
If the model has no damping, both E and E* are skipped.

### D*: adjoint of the vorticity tendency

TL:

```python
ddvrtdt[:], _ = sphere.uv_grid_to_vrtdiv_spec(ddudt, ddvdt)
```

The adjoint uses `Sphere.uv_grid_to_vrtdiv_spec_adjoint` (see [adjoints of the spectral transforms](#adjoints-of-the-spectral-transforms)):

```python
adj_ddudt[:], adj_ddvdt[:] = sphere.uv_grid_to_vrtdiv_spec_adjoint(adj_ddvrtdt, zero_spec)
```

- The TL discards the divergence output, so its adjoint is zero, which is why `zero_spec` is passed as the second argument.
- `adj_ddudt` and `adj_ddvdt` are assigned: B and C overwrite `ddudt` and `ddvdt` in every TL step, so their adjoints are zero after B*/C* of the previous adjoint step (delayed reset).
- D overwrites `ddvrtdt`, so `adj_ddvrtdt` should now be reset; that is done by the assignment in the next F*.

### C* and B*: adjoint of the tendency calculation

TL:

```python
ddudt[:] =  dvrt_grid * traj.v_grid + pv * dv_grid
ddvdt[:] = -dvrt_grid * traj.u_grid - pv * du_grid
```

These are the linearisation of the products $`\eta v`$ and $`-\eta u`$, derived in [the TL document](tangent_linear.md#b-and-c-the-product-rule).
C and B are independent of each other (neither reads what the other writes), so they can be treated together as one matrix, the same matrix as in the TL derivation:

```math
\begin{pmatrix}
  \mathrm{ddudt} \\
  \mathrm{ddvdt}
\end{pmatrix}
=
\begin{pmatrix}
   \mathrm{traj.v\_grid} & 0            & \mathrm{pv} \\
  -\mathrm{traj.u\_grid} & -\mathrm{pv} & 0
\end{pmatrix}
\begin{pmatrix}
  \mathrm{dvrt\_grid} \\
  \mathrm{du\_grid} \\
  \mathrm{dv\_grid} \\
\end{pmatrix} \textrm{.}
```

Each entry is a pointwise multiplication by a real grid field, so it is self-adjoint and the transpose is the adjoint:

```math
\begin{pmatrix}
  \mathrm{adj\_dvrt\_grid} \\
  \mathrm{adj\_du\_grid} \\
  \mathrm{adj\_dv\_grid}
\end{pmatrix}
=
\begin{pmatrix}
  \mathrm{traj.v\_grid} & -\mathrm{traj.u\_grid} \\
  0                     & -\mathrm{pv}     \\
  \mathrm{pv}           & 0
\end{pmatrix}
\begin{pmatrix}
  \mathrm{adj\_ddudt} \\
  \mathrm{adj\_ddvdt} \\
\end{pmatrix} \textrm{.}
```

This results in the adjoint equations:

```python
adj_dvrt_grid[:] =  adj_ddudt * traj.v_grid - adj_ddvdt * traj.u_grid
adj_du_grid[:]   = -adj_ddvdt * pv
adj_dv_grid[:]   =  adj_ddudt * pv
```

By the rules these should be `+=`, but `adj_dvrt_grid`, `adj_du_grid` and `adj_dv_grid` were (logically) reset to zero by G* and H* earlier in this adjoint step, so assignment is correct.
`adj_ddudt` and `adj_ddvdt` should be reset because B and C overwrite them; that is done by the assignment in the next D*.

As described in [grid fields carried between steps](#grid-fields-carried-between-steps), these three arrays are not used again in this adjoint step.
They are used by H* and G* at the start of the next adjoint step, or by the fold-in at time 0.

### A: the absolute vorticity

```python
pv[:] = traj.vrt_grid + sphere.coriolis
```

`pv` depends only on the trajectory, so it is passive and A has no adjoint (see [the TL document](tangent_linear.md#a-the-absolute-vorticity-is-passive)).
The adjoint model computes `pv` with the same line, at the same trajectory time, so that B* and C* use the same coefficients as B and C.

### Summary of the adjoint work arrays

| Adjoint array | Written by | Read by | Logical reset to zero (and where it is done) |
| ------------- | ---------- | ------- | -------------------------------------------- |
| `adj_dvrt_spec[...]` | accumulated by G*/H*, F*, E*, initialisation, `add_forcing`, fold-in | F*, E*, G*/H*, `state` | first Euler step only (`x[future] = 0` in F*) |
| `adj_ddvrtdt` | F* (`=`), then E* (in place) | D* | after D* (by the `=` in the next F*) |
| `adj_ddudt`, `adj_ddvdt` | D* (`=`) | B*/C* | after B*/C* (by the `=` in the next D*) |
| `adj_dvrt_grid`, `adj_du_grid`, `adj_dv_grid` | B*/C* (`=`) | G*/H* in the next adjoint step, or the fold-in; `state` | after G*/H* (by the `=` in B*/C*), and after the fold-in (set to zero) |


## Starting and finishing the adjoint integration

### Initialisation

The adjoint model is started with the gradient of some scalar function $`J`$ (for example a cost function or a norm) with respect to the final TL state.

`initialize_spec(adj_forcing)` copies the gradient with respect to the spectral state $`x_N`$ into `adj_dvrt_spec[current]`.
This is the slot that holds $`x_N`$ in the TL after $`N`$ steps.

`initialize_grid(adj_forcing)` takes the gradient with respect to the grid vorticity of the final state.
The TL output in grid space is $`\zeta_N = \mathbf{S}\,x_N`$ (this is what `PerturbationState.from_spec` computes), so by the chain rule

```math
\mathrm{adj\_}x_N = \mathbf{S}^*\,\mathrm{adj\_}\zeta_N = \mathbf{A}_s\,\mathrm{adj\_}\zeta_N \textrm{.}
```

The code calls `sphere.spec_to_grid_adjoint` to arrive at the spectral forcing.

The other adjoint arrays start at zero (see [grid fields carried between steps](#grid-fields-carried-between-steps)).

### Forcing at intermediate times

If $`J`$ also depends on the TL state at an intermediate time $`t_k`$, that state is used twice in the TL: by the later steps and by $`J`$.
The adjoint of using a value twice is the sum of the two adjoints, so the gradient of $`J`$ with respect to $`x_k`$ is *added* to the adjoint state when the backward integration reaches $`t_k`$:

```python
model.add_forcing(adj_forcing)   # adj_dvrt_spec[current] += adj_forcing
```

After the adjoint step that brings `datetime` to $`t_k`$, `adj_dvrt_spec[current]` holds the adjoint of the TL state at $`t_k`$, apart from the contribution still held in the adjoint grid fields (see [what the two adjoint slots hold](#what-the-two-adjoint-slots-hold)).
Adjoints are accumulated by addition, so this is the right place to add the forcing; the remaining contribution is added by H*/G* in the next adjoint step.

### Fold-in at time 0

TL `initialize_spec(dvrt_spec)` stores $`x_0`$ in the `current` slot and computes `dvrt_grid`, `du_grid` and `dv_grid` from it in the same way as G and H (`initialization.from_vrt_spec`).
These grid fields are read by TL step 1.
Its adjoint adds the G* and H* contributions to the adjoint of $`x_0`$:

```python
if self.datetime == self.reference_datetime:
    self.adj_dvrt_spec[current] += self._pending_spec()
    self.adj_dvrt_grid[:] = 0
    self.adj_du_grid[:] = 0
    self.adj_dv_grid[:] = 0
```

`_pending_spec` is the same calculation as H* and G* at the start of `adjoint_step`, applied to the adjoint grid fields that B*/C* of the last adjoint step (reversing TL step 1) has just computed.
It must happen at the end of the last adjoint step, because there is no further adjoint step to process them.
The adjoint grid fields are then set to zero, because their contribution is now in the spectral state and the `state` property would otherwise add it a second time.
After `retreat()` to step 1 the `current` slot is slot 0, the slot that `initialize_spec` wrote to.
The `future` slot was zeroed by F* in the Euler case, so `adj_dvrt_spec[current]` is the full gradient with respect to $`x_0`$.

### Gradient with respect to the grid initial perturbation

The adjoint model gives the gradient with respect to the *spectral* initial state $`x_0`$.
TL `initialize_grid(dvrt_grid)` first computes $`x_0 = \mathbf{A}_s\,\zeta_0`$ (and then recomputes the grid fields from $`x_0`$, as `initialize_spec` does).
If the gradient with respect to the grid field $`\zeta_0`$ is needed, apply $`\mathbf{A}_s^* = \mathbf{S}`$ to the adjoint model output: `sphere.grid_to_spec_adjoint(adj_x0)`.


## Adjoints of the spectral transforms

Each transform is linear, so it has an adjoint, which `Sphere` implements as a method of the same name with an `_adjoint` suffix.
These are adjoints with respect to the [inner products](#inner-products) above, and follow from the orthonormal spherical harmonics and from the analysis being a quadrature with the area weights.
The symbols are those of [the spectral transform method](model_description.md#the-spectral-transform-method):

- **Scalar:** synthesis and analysis are each other's adjoint, $`\mathbf{S}^* = \mathbf{A}_s`$ and $`\mathbf{A}_s^* = \mathbf{S}`$. This holds for any grid field, not only band-limited ones.
- **Vector:** the vector harmonics have squared norm $`l(l+1)`$ rather than 1, so $`\mathbf{V}^* = \mathbf{L}\,\mathbf{A}_v`$ and $`\mathbf{A}_v^* = \mathbf{V}\,\mathbf{L}^{-1}`$, with $`\mathbf{L} = \mathrm{diag}(l(l+1))`$.

| Transform | Operator | Adjoint | Method |
| --------- | -------- | ------- | ------ |
| `spec_to_grid` | $`\mathbf{S}`$ | $`\mathbf{A}_s`$ | `spec_to_grid_adjoint` |
| `grid_to_spec` | $`\mathbf{A}_s`$ | $`\mathbf{S}`$ | `grid_to_spec_adjoint` |
| `vrtdiv_spec_to_uv_grid` | $`\mathbf{V}\,\Lambda_H`$ | $`\Lambda_H\,\mathbf{L}\,\mathbf{A}_v`$ | `vrtdiv_spec_to_uv_grid_adjoint` |
| `uv_grid_to_vrtdiv_spec` | $`\Lambda_D\,\mathbf{A}_v`$ | $`\mathbf{V}\,\mathbf{L}^{-1}\,\Lambda_D`$ | `uv_grid_to_vrtdiv_spec_adjoint` |

Each method is checked with an inner product test (see [testing the adjoint](#testing-the-adjoint)).


## Testing the adjoint

The adjoint is tested in the same way throughout, with the inner product test (also called the dot-product test).
An operator $`\mathbf{L}^*`$ is the adjoint of $`\mathbf{L}`$ if

```math
\langle \mathbf{L}\,x, y \rangle_Y = \langle x, \mathbf{L}^*\, y \rangle_X \textrm{,}
```

for all $`x`$ and $`y`$.
The test draws random $`x`$ and $`y`$, evaluates both sides with the [inner products](#inner-products) above, and checks that they agree to rounding error.
It only needs to be able to apply $`\mathbf{L}`$ and $`\mathbf{L}^*`$, so it does not depend on how the adjoint was derived, and any mistake (a missing term, a wrong sign, in-place updates in the wrong order, or the wrong slot) shows up as a mismatch.

Because the test works for any linear operator, each part with its own adjoint is tested separately:

- the spectral transforms (G*, H*, D*),
- the damping (E*),
- the leapfrog step and time filter (F*), for both the Euler and leapfrog cases,
- the whole adjoint model over several steps, including the fold-in at time 0.

Testing the parts separately locates an error, and the whole-model test checks that they are put together correctly: the order of the operators, the slot indices, the resets, and the grid fields carried between steps.
B*/C* are not tested separately, because pointwise multiplications are self-adjoint, so they are covered by the whole-model test.
