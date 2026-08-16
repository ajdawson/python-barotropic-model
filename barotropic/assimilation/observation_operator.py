"""
Observation operator implementation for the spectral vorticity model.

The `ObservationOperator` defined here allows the computation of model
observation equivalents for spectral vorticity fields, as well as the
adjoint of this operation.

The operator is structured so that each possible observation type is
implemented by its own component, so that algorithms for handling
different observation types can be kept separate from one another,
whilst the main `ObservationOperator` handles applying each component
to the relevant observations and composing the results of each of the
components.

At the current time, there is only one component for handling wind
observations. However, should anyone want to implement code for handling
say geopotential height observations they could do it by implementing a
new component for this obs type and adding it to the list of available
components used by `ObservationOperator`.

The core job of the `ObservationOperator` is to identify which component
needs to handle which observation type and apply the correct operator
for each observation. That code would be fairly simple to read, but
unfortunately we must cater for an additional complication. 4D-Var
systems don't process all observations in one go, instead they batch
them into time slots and process each slot separately. Both the main
`ObservationOperator` and any components (e.g. `WindObsComponent`) must
be timeslot-aware, and be able to perform their computations on only the
subset of observations that belong to a particular time slot. This adds
some cognitive overhead when trying to read the code. The mechanics of
all the masking and indexing is handled by the `TimeSlot` object defined
in the `barotropic.assimilation.observations` module.

"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from barotropic.assimilation.interpolation import (
    bilinear_interp,
    bilinear_interp_adjoint,
    compute_weights_geo,
)
from barotropic.assimilation.observations import Observations, TimeSlot
from barotropic.initialization import zero_spectral_field
from barotropic.transforms import SpecType, Sphere


class ObservationOperator:
    """
    Composable observation operator built from typed components.

    Provides forward and adjoint mappings between model state (spectral
    vorticity) and observation space. The forward method ``H(x)`` maps
    a spectral vorticity field to a vector of observation equivalents,
    and the adjoint method ``H^T(y)`` maps an observation-space vector
    back to a spectral vorticity field.

    It is assumed that the operator is linear, meaning that:

        H(x + dx) = H(x) + H(dx).

    This is likely to be true for all physically meaningful observation
    equivalents one could define for a barotropic vorticity model. If
    the model were more complex and observations such as satellite
    radiances or radar reflectivity were assimilated then some parts of
    the observation operator would be non-linear and we'd need two
    different forward methods, one nonlinear for computing innovations
    ``y - H(x_b)`` and one linear for residuals ``(H dx - d)``. However,
    a single forward method suffices for this simplified system.

    The operator is composed of components that handle the operator for
    each observation type. Adding a new observation type is a case of
    adding a new component that handles that type.

    """

    def __init__(self, sphere: Sphere, obs: Observations):
        """
        Create an observation operator for a given set of observations.

        Arguments
        ---------

        sphere
            A ``Sphere`` instance representing the model geometry.

        obs
            The observation set to build the operator for. Interpolation
            weights are pre-computed for all observation locations.

        """
        # Interpolation weights are pre-computed for all observations (all
        # types at all times). Each component receives the full interpolator
        # and is responsible for selecting which subset of locations to
        # interpolate to match the observation types it handles, caching the
        # subsets it creates so they are only selected once.
        interpolator = BilinearInterpolator.for_observations(sphere, obs)

        self._obs = obs
        self._sphere = sphere
        self._components = [WindObsComponent(sphere, obs, interpolator)]

        # Every observation type must be handled by some component, otherwise
        # the corresponding entries of the forward operator's result would
        # never be filled in.
        handled = {t for comp in self._components for t in comp.obs_types}
        unhandled = sorted(str(t) for t in set(obs.obs_types) - handled)
        if unhandled:
            raise ValueError(
                f"no observation operator component handles obs types: {unhandled}"
            )

    def forward(self, vrt_spec: SpecType, slot: TimeSlot | None = None) -> np.ndarray:
        """
        Apply the observation operator: H(x).

        Maps a spectral vorticity field to a vector of observation
        equivalents. If a ``TimeSlot`` is provided, only observations
        within that time window are evaluated and the returned vector
        has length ``len(slot.mask)``. Otherwise, all observations are
        evaluated and the returned vector has the same length as the
        full observation set.

        Arguments
        ---------

        vrt_spec
            Spectral vorticity field.

        slot
            Optional time slot to restrict evaluation to a subset of
            observations.

        """
        # Number of observations is either all of them in the case of no slot,
        # or the number of observations (of all types) that belong to the slot
        # if one was provided.
        n = len(slot.mask) if slot else len(self._obs)
        # Every element is filled in below, since the constructor ensures
        # that every observation type is handled by a component.
        result = np.empty(n, dtype=np.float64)

        # Loop over components, dispatching the observations of the type they
        # handle to them.
        for comp in self._components:
            # The component is given the current slot so it can operate on
            # only the required observations.
            sub = comp.forward(vrt_spec, slot)

            # Each component's forward method returns a dictionary mapping
            # observation type to an array of observation equivalents. These
            # arrays need to be reassembled into the same order as the input
            # obs vector so that they match up.
            for obs_type, values in sub.items():
                # If we are using all obs (no slot) then we use the pre-stored
                # mask that marks where this particular observation type goes
                # in the global obs vector. If we are using a slot then our
                # obs vector only contains the obs for the current slot, so we
                # instead need to know where this type belongs in that smaller
                # vector, this information is held by the time slot.
                local = (
                    slot.type_local[obs_type] if slot else self._obs.type_mask(obs_type)
                )
                result[local] = values

        return result

    def adjoint(self, y_vec: np.ndarray, slot: TimeSlot | None = None) -> SpecType:
        """
        Apply the adjoint observation operator: H^T(y).

        Maps an observation-space vector back to a spectral vorticity
        field. This is the adjoint of ``forward`` with respect to the
        Euclidean inner product in observation space and the sphere's
        spectral inner product.

        If a ``TimeSlot`` is provided, ``y_vec`` should be a sub-vector
        corresponding to the observations in that time window.

        Arguments
        ---------

        y_vec
            A vector in observation space.

        slot
            Optional time slot. If provided, ``y_vec`` has length
            ``len(slot.mask)`` and corresponds to the observations in
            that time window.

        """
        # Start with a zero spectral field, we'll accumulate sensitivities
        # from each component in this array.
        result = zero_spectral_field(self._sphere)

        # Loop over the components,
        for comp in self._components:
            # The sensitivities for the given component's handled observation
            # types are collected in a dictionary mapping obs type to its
            # sensitivity vector.
            sensitivities = {
                # The indexes that correspond to the current obs type depend
                # on whether a time slot is requested. If not then the required
                # sensitivities are identified by the global type mask. When a
                # slot is requested the input vector will be for the current
                # time slot only so we need the indices within that vector
                # where we'll find the required observation type
                obs_type: y_vec[
                    slot.type_local[obs_type] if slot else self._obs.type_mask(obs_type)
                ]
                for obs_type in comp.obs_types
            }

            # Accumulate the result of each component's adjoint in the result.
            result += comp.adjoint(sensitivities, slot)

        return result


class WindObsComponent:
    """
    An observation operator component that handles u_wind and v_wind
    observations jointly via a single spectral transform.

    """

    obs_types = ("u_wind", "v_wind")

    def __init__(
        self, sphere: Sphere, obs: Observations, interpolator: BilinearInterpolator
    ):
        """
        Create a wind observation component.

        Arguments
        ---------

        sphere
            A ``Sphere`` instance representing the model geometry.

        obs
            The observation set. Must contain both ``u_wind`` and
            ``v_wind`` observation types.

        interpolator
            Interpolator with pre-computed interpolation weights for all
            observation locations.

        """
        missing = [t for t in self.obs_types if t not in obs.obs_types]
        if missing:
            raise ValueError(
                f"wind observations require both u_wind and v_wind, missing: {missing}"
            )

        self._sphere = sphere
        self._zero_spec = zero_spectral_field(sphere)
        self._interpolator = interpolator

        # Global masks for each observation type are extracted and stored so
        # we don't need the `obs` once this object has been initialized.
        self._u_mask = obs.type_mask("u_wind")
        self._v_mask = obs.type_mask("v_wind")

        # Interpolators restricted to the u and v obs of each time slot (key
        # None when no slot is used), created on first use and then reused.
        self._slot_interpolators: dict[
            tuple[datetime, datetime] | None,
            tuple[BilinearInterpolator, BilinearInterpolator],
        ] = {}

    def forward(
        self, vrt_spec: SpecType, slot: TimeSlot | None = None
    ) -> dict[str, np.ndarray]:
        """
        Spectral vorticity to model equivalents per observation type.

        Arguments
        ---------

        vrt_spec
            Spectral vorticity field.

        slot
            Optional time slot to restrict to a subset of observations.

        """
        # Get the interpolators for the u_wind and v_wind observations within
        # the requested slot, or all of them if there is no slot.
        u_interp, v_interp = self._interpolators(slot)

        # Transform the spectral vorticity field to u- and v-wind components
        # in grid space.
        u_grid, v_grid = self._sphere.vrtdiv_spec_to_uv_grid(vrt_spec, self._zero_spec)

        # Return the u- and v-wind components interpolated to the locations of
        # the observations.
        return {
            "u_wind": u_interp.forward(u_grid),
            "v_wind": v_interp.forward(v_grid),
        }

    def adjoint(
        self, sensitivities: dict[str, np.ndarray], slot: TimeSlot | None = None
    ) -> SpecType:
        """
        Adjoint: per-type sensitivity vectors to spectral vorticity.

        Arguments
        ---------

        sensitivities
            A dictionary mapping observation type names to their
            corresponding sensitivity vectors.

        slot
            Optional time slot to restrict to a subset of observations.

        """
        # This function performs the adjoint of each operation in the forward
        # operator, in reverse order.
        #
        # We start out similarly by getting the interpolators for the
        # observations we are working with.
        u_interp, v_interp = self._interpolators(slot)

        # The first job is to perform the adjoint of bilinear interpolation
        # for both the u- and v-wind components. This maps the sensitivities
        # at the observation locations to the model grid space.
        u_grid_adj = u_interp.adjoint(sensitivities["u_wind"])
        v_grid_adj = v_interp.adjoint(sensitivities["v_wind"])

        # The grid-space sensitivities of the u- and v-wind components are then
        # transformed into a spectral space via the adjoint of the transform
        # that was used in the forward operator to transform vorticity to u-
        # and v-wind components.
        vrt_adj, _ = self._sphere.vrtdiv_spec_to_uv_grid_adjoint(u_grid_adj, v_grid_adj)
        return vrt_adj

    def _interpolators(
        self, slot: TimeSlot | None
    ) -> tuple[BilinearInterpolator, BilinearInterpolator]:
        # The u_wind and v_wind interpolators for a slot are created the first
        # time the slot is seen and reused after that. Slots are keyed by their
        # time bounds, since a TimeSlot holds arrays and so is not hashable.
        key = (slot.start, slot.end) if slot else None
        if key not in self._slot_interpolators:
            # Identify the locations in the observation vector where we'll
            # find the u_wind and v_wind observation types. If a slot is
            # requested then we only want the indices where the type occurs
            # within the requested slot. Otherwise we are operating on all
            # observations so we can just select all indices that match the
            # required obs type. These are always indices into the full
            # vector, since the full interpolator has weights for all
            # observations and knows nothing about time slots.
            u_mask = slot.type_masks["u_wind"] if slot else self._u_mask
            v_mask = slot.type_masks["v_wind"] if slot else self._v_mask
            self._slot_interpolators[key] = (
                self._interpolator.subset(u_mask),
                self._interpolator.subset(v_mask),
            )
        return self._slot_interpolators[key]


class BilinearInterpolator:
    """
    Interpolator with cached weights for interpolating gridded fields to
    the location of a set of observations, as well as the adjoint of
    this operation.

    An interpolator built with `for_observations` holds weights for all
    observation locations. Callers that need only some of the locations
    (e.g. one observation type in one time slot) should create a
    restricted interpolator with `subset` once and reuse it, since
    selecting the weights makes a copy of them.

    """

    def __init__(
        self, flat_indices: np.ndarray, weights: np.ndarray, area_weights: np.ndarray
    ):
        """
        Create an interpolator from pre-computed indices and weights.

        Arguments
        ---------

        flat_indices
            Flattened grid indices of the 4 grid points surrounding each
            observation location, shape (4, N_obs).

        weights
            The interpolation weight of each of those grid points,
            shape (4, N_obs).

        area_weights
            The area weights of the grid being interpolated from, which
            define its inner product (see ``Sphere.grid_inner_product``).

        """
        self._flat_indices = flat_indices
        self._weights = weights
        self._area_weights = area_weights

    @classmethod
    def for_observations(
        cls, sphere: Sphere, obs: Observations
    ) -> BilinearInterpolator:
        """
        Pre-compute bilinear interpolation weights for all observations.

        Arguments
        ---------

        sphere
            A ``Sphere`` instance representing the model geometry.

        obs
            The observation set whose locations are used to compute
            weights.

        """
        # This is the pre-compute of the weights/indices. Computing these once
        # and re-using them every time interpolation is required saves a lot
        # of overhead for each interpolation call as there may potentially be many
        # calls (each observation type is interpolated separately, and if time
        # slots are used then the observation operator is applied for each
        # slot separately which will trigger an interpolation for each obs
        # type).
        flat_indices, weights = compute_weights_geo(
            obs.lons, obs.lats, sphere.lon_degrees, sphere.lat_degrees
        )
        return cls(flat_indices, weights, sphere.area_weights)

    def subset(self, mask: np.ndarray) -> BilinearInterpolator:
        """
        An interpolator restricted to a subset of the observation
        locations.

        Arguments
        ---------

        mask
            Integer index array selecting the observation locations to
            keep, in the order they should appear in the output.

        """
        # Advanced indexing copies, so callers should create each subset once
        # and reuse it rather than selecting on every call.
        return BilinearInterpolator(
            self._flat_indices[:, mask], self._weights[:, mask], self._area_weights
        )

    def forward(self, grid_field: np.ndarray) -> np.ndarray:
        """
        Interpolate a grid field to observation locations.

        Arguments
        ---------

        grid_field
            A 2D grid field (shape: grid_shape).

        """
        return bilinear_interp(grid_field, self._flat_indices, self._weights)

    def adjoint(self, obs_vector: np.ndarray) -> np.ndarray:
        """
        Adjoint of interpolation: observation vector to grid field.

        This is the adjoint with respect to the Euclidean inner product
        in observation space and the sphere's area-weighted grid inner
        product. The scatter of ``bilinear_interp_adjoint`` is the
        adjoint with respect to the unweighted grid inner product, so it
        is divided by the area weights.

        Arguments
        ---------

        obs_vector
            A vector of values at this interpolator's observation
            locations.

        """
        scattered = bilinear_interp_adjoint(
            obs_vector, self._flat_indices, self._weights, self._area_weights.shape
        )
        return scattered / self._area_weights
