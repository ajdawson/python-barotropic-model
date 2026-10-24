"""IO interfaces for representing model output."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Protocol, Self

import numpy as np
import xarray as xr

from barotropic.transforms import GridType, SpecType, Sphere


# ----------------------------------------------------------------------
# Model state representations, these handle arrays without metadata so
# are suitable for passing information between models with compatible
# geometries but not for general output.
# ----------------------------------------------------------------------


@dataclass
class State:
    """An instantaneous nonlinear model state."""

    vrt_spec: SpecType
    vrt_grid: GridType
    psi_grid: GridType
    u_grid: GridType
    v_grid: GridType

    @classmethod
    def from_spec(cls, sphere: Sphere, vrt_spec: SpecType) -> Self:
        vrt_grid = sphere.spec_to_grid(vrt_spec)
        u_grid, v_grid = sphere.vrtdiv_spec_to_uv_grid(
            vrt_spec, np.zeros_like(vrt_spec)
        )
        psi_spec = sphere.inverse_laplacian * vrt_spec
        psi_grid = sphere.spec_to_grid(psi_spec)

        return cls(
            vrt_spec=vrt_spec.copy(),
            vrt_grid=vrt_grid,
            psi_grid=psi_grid,
            u_grid=u_grid,
            v_grid=v_grid,
        )


@dataclass
class PerturbationState:
    """A perturbation state from the tangent linear (TL) model."""

    dvrt_spec: SpecType
    dvrt_grid: GridType
    dpsi_grid: GridType
    du_grid: GridType
    dv_grid: GridType

    @classmethod
    def from_spec(cls, sphere: Sphere, dvrt_spec: SpecType) -> Self:
        dvrt_grid = sphere.spec_to_grid(dvrt_spec)
        du_grid, dv_grid = sphere.vrtdiv_spec_to_uv_grid(
            dvrt_spec, np.zeros_like(dvrt_spec)
        )
        dpsi_spec = sphere.inverse_laplacian * dvrt_spec
        dpsi_grid = sphere.spec_to_grid(dpsi_spec)

        return cls(
            dvrt_spec=dvrt_spec.copy(),
            dvrt_grid=dvrt_grid,
            dpsi_grid=dpsi_grid,
            du_grid=du_grid,
            dv_grid=dv_grid,
        )


@dataclass
class AdjointState:
    """
    An adjoint state from the adjoint model.

    The spectral sensitivity is a gradient with respect to the spectral
    state, under the sphere's spectral inner product. The grid
    sensitivity is the gradient with respect to a grid vorticity field
    that is analysed to give the spectral state, under the sphere's grid
    inner product, and is computed with the adjoint of the analysis.

    """

    sens_spec: SpecType
    sens_grid: GridType

    @classmethod
    def from_spec(cls, sphere: Sphere, spec: SpecType) -> Self:
        return cls(
            sens_spec=spec.copy(),
            sens_grid=sphere.grid_to_spec_adjoint(spec),
        )


# ----------------------------------------------------------------------
# Output encoders to convert the raw model output to something more
# amenable to further analysis.
#
# An encoder for xarray datasets is provided, you could write your own
# if you wanted something different.
#
# ----------------------------------------------------------------------

# A sum type that is one of the above output types.
StateType = State | PerturbationState | AdjointState


class OutputEncoder(Protocol):
    def encode_state(self, dt: datetime, state: StateType) -> Any: ...
    def encode_state_dict(self, state_dict: dict[datetime, StateType]) -> Any: ...


class XOutputEncoder:
    """Encode model output as an `xarray.Dataset`."""

    def __init__(self, sphere: Sphere):
        """
        Initialization requires a `Sphere` instance that describes the
        model geometry, the resulting instance will be able to encode
        output from any model using that geometry.

        Arguments
        ---------

        sphere
            The `Sphere` describing the model geometry.

        """
        self._init_spec(sphere)
        self._init_grid(sphere)

        self._attributes = {
            "vrt_spec": {
                "long_name": "spectral coefficients of atmosphere upward relative vorticity"
            },
            "vrt_grid": {
                "standard_name": "atmosphere_upward_relative_vorticity",
                "units": "s-1",
            },
            "u_grid": {"standard_name": "eastward_wind", "units": "m s-1"},
            "v_grid": {"standard_name": "northward_wind", "units": "m s-1"},
            "psi_grid": {
                "standard_name": "atmosphere_horizontal_streamfunction",
                "units": "m2 s-1",
            },
            "dvrt_spec": {
                "long_name": "spectral coefficients of atmosphere upward relative vorticity perturbation"
            },
            "dvrt_grid": {
                "long_name": "atmosphere upward relative vorticity perturbation",
                "units": "s-1",
            },
            "du_grid": {"long_name": "eastward wind perturbation", "units": "m s-1"},
            "dv_grid": {"long_name": "northward wind perturbation", "units": "m s-1"},
            "dpsi_grid": {
                "long_name": "atmosphere horizontal streamfunction perturbation",
                "units": "m2 s-1",
            },
            "sens_spec": {"long_name": "spectral coefficients of adjoint sensitivity"},
            "sens_grid": {"long_name": "adjoint sensitivity"},
        }

    def encode_state(self, dt: datetime, state: StateType) -> xr.Dataset:
        """Encode a model state at a particular time."""
        vars = {}

        for var_name, var_data in asdict(state).items():
            var_attrs = self._attributes[var_name]
            vars[var_name] = self._build_variable(dt, var_name, var_attrs, var_data)

        return xr.Dataset(vars)

    def encode_state_dict(self, state_dict: dict[datetime, StateType]) -> xr.Dataset:
        """
        Encode a time series represented by a dictionary mapping
        datetimes to states. This is the format output by the
        `run_with_history` and `run_adjoint_with_history` integrators.

        """
        time_series = None

        for time, state in state_dict.items():
            ds = self.encode_state(time, state)

            if time_series is None:
                time_series = ds
            else:
                time_series = xr.concat([time_series, ds], data_vars="all", dim="time")

        if time_series is None:
            raise ValueError("empty state_dict is not allowed")

        return time_series

    def _build_variable(
        self,
        time: datetime,
        name: str,
        attrs: dict[str, str],
        values: np.ndarray,
    ) -> xr.DataArray:
        if name.endswith("_grid"):
            return xr.DataArray(
                data=values,
                name=name,
                dims=self._grid_dims,
                coords=self._inject_time_coord(time, self._grid_coords),
                attrs=attrs,
            )

        elif name.endswith("_spec"):
            return xr.DataArray(
                data=values,
                name=name,
                dims=self._spec_dims,
                coords=self._inject_time_coord(time, self._spec_coords),
                attrs=attrs,
            )

        else:
            raise ValueError(f"don't know how to handle variable {name}")

    def _inject_time_coord(
        self, time: datetime, coords: dict[str, Any]
    ) -> dict[str, Any]:
        new_coords = {}
        new_coords.update(coords)
        new_coords["time"] = xr.DataArray(time, attrs={"standard_name": "time"})
        return new_coords

    def _init_spec(self, sphere: Sphere):
        spec_index = xr.Variable(
            "spec_index",
            np.arange(len(sphere.l)),
            attrs={"long_name": "spectral index"},
        )

        spec_l = xr.Variable(
            "l",
            sphere.l,
            attrs={"long_name": "spherical harmonic degree"},
        )

        spec_m = xr.Variable(
            "m",
            sphere.m,
            attrs={"long_name": "spherical harmonic order"},
        )

        self._spec_dims = ["spec_index"]

        self._spec_coords = {
            "spec_index": spec_index,
            "l": (["spec_index"], spec_l),
            "m": (["spec_index"], spec_m),
        }

    def _init_grid(self, sphere: Sphere):
        lat = xr.Variable(
            "lat",
            sphere.lat_degrees,
            attrs={
                "standard_name": "latitude",
                "units": "degrees_north",
            },
        )

        lon = xr.Variable(
            "lon",
            sphere.lon_degrees,
            attrs={
                "standard_name": "longitude",
                "units": "degrees_east",
            },
        )

        self._grid_dims = ["lat", "lon"]

        self._grid_coords = {
            "lat": lat,
            "lon": lon,
        }
