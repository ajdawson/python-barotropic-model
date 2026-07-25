"""
IO interfaces for representing model output.

This module contains an IO interface that represents the model output as
an `xarray.Dataset` instance, providing a convenient and familiar way to
work with the model output. The `XarrayIO` class is designed so that it
could serve as a template for other IO representations if desired, the
same interface (set of methods and arguments) could be used to create a
new class that is a drop-in replacement for `XarrayIO` using some other
data representation.

"""

from __future__ import annotations

from dataclasses import dataclass
from enum import auto, Enum
from typing import Any, Protocol

import numpy as np
import xarray as xr

from barotropic.transforms import GridType, SpecType, Sphere


@dataclass
class IState:
    """
    An instantaneous state, represented by arrays.

    The arrays stored are references to the arrays used in the model and
    and as such modifications to them will be seen by the model.

    """

    vrt_spec: SpecType
    vrt_grid: GridType
    u_grid: GridType
    v_grid: GridType


class FieldType(Enum):
    """Field type enumeration for IO interfaces."""

    GRIDPOINT = auto()
    SPECTRAL = auto()


class XarrayIO:
    """
    An IO interface using `xarray.Dataset` as the output data
    representation.

    The IO interface provides a way of turning model state in to an
    arbitrary state representation via the `build_state` method.
    """

    def __init__(
        self, sphere: Sphere, field_info: dict[str, tuple[FieldType, dict[str, Any]]]
    ) -> None:
        """
        Initialise the IO interface.

        Arguments
        ---------

        sphere
            The sphere discretizing the model the IO interface is
            serving. This argument is used to determine metadata for
            dimensions etc.

        field_info
            A mapping from field names to metadata about the field.
            The metadata consists of a 2-tuple containing the type of
            the field (gridpoint or spectral), and a dictionary defining
            any other metadata for the field. The field type is required
            but the metadata may be an empty dictionary.

        """

        def create_dim(name, data, standard_name, units):
            return xr.Variable(
                name, data, attrs={"standard_name": standard_name, "units": units}
            )

        # Grid coordinate variables are static and can be created just once.
        lat_coord = create_dim("lat", sphere.lat_degrees, "latitude", "degrees_north")
        lon_coord = create_dim("lon", sphere.lon_degrees, "longitude", "degrees_east")
        l_coord = xr.Variable("l", sphere.l)
        m_coord = xr.Variable("m", sphere.m)
        spec_index_coord = xr.Variable("spec_index", np.arange(len(sphere.l)))
        self._grid_coords = {"lat": lat_coord, "lon": lon_coord}
        self._grid_dims = ["lat", "lon"]
        self._spec_coords = {
            "l": ("spec_index", l_coord),
            "m": ("spec_index", m_coord),
            "spec_index": spec_index_coord,
        }
        self._spec_dims = ["spec_index"]

        # Check input field information and store it if valid
        for field_id, info in field_info.items():
            try:
                (field_type, metadata) = info
            except ValueError:
                raise ValueError(
                    f"field information must be a 2-tuple: (field_type, metadata), got {info} for field id {field_id}"
                ) from None

            if not isinstance(field_type, FieldType):
                raise ValueError(
                    f"field_type must be a member of the FieldType enum, got {field_type}"
                )

        self._field_info = field_info

    def build_state(self, time: int, state_map: dict[str, np.ndarray]) -> xr.Dataset:
        """
        Build a model state representation from the model state arrays.

        Arguments
        ---------

        time
            The model time in seconds.

        state_map
            A mapping from field names (defined when the IO interface
            instance was initialized) to numpy.ndarrays containing the
            field values.

        """
        fields = {}

        for field_id, field_values in state_map.items():
            try:
                (field_type, metadata) = self._field_info[field_id]
            except KeyError:
                raise ValueError(f"received unexpected field with id: {field_id}")

            if field_type == FieldType.SPECTRAL:
                fields[field_id] = self._spec_variable(
                    time, field_values, field_id, metadata
                )
            elif field_type == FieldType.GRIDPOINT:
                fields[field_id] = self._grid_variable(
                    time, field_values, field_id, metadata
                )

        return xr.Dataset(fields)

    def trajectory_builder(self) -> XarrayTrajectoryBuilder:
        """Return the trajectory builder for this instance."""
        return XarrayTrajectoryBuilder()

    def _grid_variable(self, time, data, name, metadata):
        grid_coords = {"time": time}
        grid_coords.update(self._grid_coords)
        return xr.DataArray(
            data=data,
            coords=grid_coords,
            dims=self._grid_dims,
            name=name,
            attrs=metadata,
        )

    def _spec_variable(self, time, data, name, metadata):
        spec_coords = {"time": time}
        spec_coords.update(self._spec_coords)
        return xr.DataArray(
            data=data,
            coords=spec_coords,
            dims=self._spec_dims,
            name=name,
            attrs=metadata,
        )


class XarrayTrajectoryBuilder:
    """
    An interface to incrementally build a trajectory, represented as an
    `xarray.Dataset`.

    The trajectory can be added to by calling the `add_state` method,
    and the trajectory retrieved by calling the `trajectory` method.

    """

    def __init__(self) -> None:
        super().__init__()
        self._trajectory = xr.Dataset(
            coords={"time": xr.Variable("time", np.empty(0, dtype=np.int64))}
        )

    def add_state(self, state: xr.Dataset) -> None:
        """
        Add a state to the trajectory.

        Arguments
        ---------

        state
            A state represented as an `xarray.Dataset`, which must have
            a 'time' coordinate with a unique value not previously used
            in the trajectory.

        """
        self._trajectory = xr.concat(
            [self._trajectory, state], data_vars="all", dim="time"
        )

    def trajectory(self) -> xr.Dataset:
        """
        Returns the trajectory so far and an `xarray.Dataset`.

        If no states have yet been added via `add_state` the trajectory
        will be an empty `xarray.Dataset` instance.

        """
        return self._trajectory


# ----------------------------------------------------------------------------
# Protocol definitions for IO providers
#
# Want the model output to be represented by something other than an
# `xarray.Dataset`? If so, you can create a drop-in replacement for XarrayIO
# by implementing your own classes using the same method names and arguments.
# The formal way of saying this is you need to create classes that conform to
# a protocol.
#
# The protocol definitions below set out what methods are required by classes
# implementing the protocol. These definitions are used by static type
# checking tools (such as Pylance in VSCode) to verify that any object used
# in-place of XarrayIO conforms to the correct protocol (e.g., see the type
# annotation of the io_interface_class argument in the Model.__init__ method.
#
# ----------------------------------------------------------------------


class _TrajectoryProvider(Protocol):
    def add_state(self, state: Any) -> None: ...
    def trajectory(self) -> Any: ...


class IOProvider(Protocol):
    def __init__(
        self,
        sphere: Sphere,
        field_info: dict[str, tuple[FieldType, dict[Any, Any]]],
    ) -> None: ...

    def build_state(self, time: int, state_map: dict[str, np.ndarray]) -> Any: ...

    def trajectory_builder(self) -> _TrajectoryProvider: ...
