# Changelog


## v2.0.0


### Significant features


#### Tangent linear and adjoint models

The tangent linear of the barotropic model has been implemented in `barotropic.tangent_linear.Model`.
This model is a linear propagator of vorticity perturbations relative to a background linearization trajectory.

The adjoint of the tangent linear model is also provided in `barotropic.adjoint.Model`.
The adjoint integrates sensitivities backward in time from the end of a trajectory to the beginning.

These models have many applications in numerical weather prediction, including in data assimilation and ensemble initialization.


#### 3D-Var and 4D-Var data assimilation

A toolbox of basic parts required for variational data assimilation has been included, along with notebooks providing worked examples of data assimilation, and introductions to each of the components required.


#### Singular vectors

The `barotropic.svs` module uses the tangent linear and adjoint models to compute singular vectors of the tangent linear propagator, demonstrating how initial condition perturbations for an ensemble might be generated.
A notebook providing a worked example is included.


#### Documentation

Documentation of the formulation of the nonlinear, tangent linear and adjoint models is now provided in the `docs/` directory.


### Breaking changes


#### Installation and requirements

Python 3.12 or newer is now required, support for Python 3.11 has been dropped.
`scipy` is now a required dependency.

The recommended installation method is now [uv](https://docs.astral.sh/uv/), using `uv sync` to install the package and all its dependencies at the versions specified in `uv.lock`.
Installation with pip is still supported, the notebook dependencies are now defined in a dependency group and can be installed with `pip install -e . --group notebooks` (requires pip 25.1 or newer).
See the [README](README.md) for details.


#### Creating `Model` instances

Models now require their timestep to be specified as a `timedelta` instance instead of an integer number of seconds.
Accordingly the `Model.dt` attribute is now a `timedelta`.
An optional reference datetime may also be provided to tell the model what its base time is.
This is used to track the date/time of the model integration via the `Model.datetime` attribute.
If you opt not to provide it a default of 0001-01-01T00:00:00 will be used.

The `damping` optional argument now behaves differently.
Previously omitting this argument meant no spectral damping would be applied, but now it will mean that spectral damping will be applied using the default `SpectralDamping` options for the model's `sphere`.
The user now has to explicitly pass `damping=None` to turn off spectral damping.
The behaviour when passing a `SpectralDamping` instance is unchanged.
The `damping` argument is now the fourth positional argument instead of the third, code should now always use a named argument to specify damping when constructing a model.


#### `Model` initial conditions

The initialization methods on `barotropic.model.Model` have been renamed:
* `initialize_with_vrt_grid` -> `initialize_grid`
* `initialize_with_vrt_spec` -> `initialize_spec`


#### `Model` attributes

The `time` attribute has been removed, replaced with `datetime`.
The `state` attribute now returns a 'raw' model state represented by a `State` instance.
Similarly the tangent linear and adjoint models return `PerturbationState` and `AdjointState` instances respectively.


#### Model integration

The model integration has moved from methods on the `barotropic.model.Model` class to functions defined in `barotropic.integration`.
These leverage new `ForwardModel` and `AdjointModel` protocols that allow the reuse of these functions on other model classes without enforcing an inheritance structure.

The following methods are removed:

* `barotropic.model.Model.run`
* `barotropic.model.Model.run_trajectory`
* `barotropic.model.Model.run_with_snapshots`

and are replaced with the following

* `barotropic.integration.run`
* `barotropic.integration.run_with_history`
* `barotropic.integration.run_with_snapshots`

These functions accept `timedelta` arguments where the methods previously accepted integer numbers of seconds, and `run_with_snapshots` now yields datetimes instead of integer seconds. The return value of `barotropic.integration.run_with_history` is now a dictionary mapping datetimes to `State`s (or `PerturbationState`s in the TL model).


#### IO handling

The handling of IO is completely revised. The models themselves no longer offer configurable IO, they always produce instances of `State`, `PerturbationState` or `AdjointState`.
The `io_interface_class` argument to `Model` has been removed, as have `FieldType`, `XarrayIO`, `XarrayTrajectoryBuilder` and `IOProvider` from `barotropic.io`.
A new protocol `barotropic.io.OutputEncoder` is introduced, which describes an object that can convert either a single state or a time series of states to some other kind of data structure.
An implementation of this protocol that converts states to `xarray.Dataset`s is provided: `barotropic.io.XOutputEncoder`.

An `OutputEncoder` can be used after-the-fact to convert model output into the desired format.
However, for convenience there is a `barotropic.integration.run_with_history_encoded` that accepts an output encoder as its first argument and will automatically encode the output.

The `xarray.Dataset`s produced by `XOutputEncoder` differ from those produced in v1.0.0.
The `time` coordinate now contains datetimes instead of an integer number of seconds, and a streamfunction variable `psi_grid` is now included.


## v1.0.0

Initial release.
