from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from os import PathLike
from typing import Optional, Self, Sequence

from barotropic.assimilation.interpolation import nearest_grid_indices
from barotropic.time import Window
from barotropic.transforms import Sphere

import numpy as np


@dataclass(frozen=True)
class Observation:
    """Immutable observation record. Holds only static metadata and values."""

    time: datetime
    lat: float
    lon: float
    platform: str
    obs_type: str
    value: float
    sigma: float


@dataclass(frozen=True)
class TimeSlot:
    """
    A time window and the observation indices within it.

    Stores pre-computed full-vector indices (for selecting interpolation
    weights) and local indices (for assembling sub-vectors) so that no
    index arithmetic is needed at evaluation time.

    """

    start: datetime
    end: datetime
    mask: np.ndarray
    type_masks: dict[str, np.ndarray]
    type_local: dict[str, np.ndarray]
    platform_masks: dict[str, np.ndarray]
    platform_local: dict[str, np.ndarray]

    @property
    def num_obs(self) -> int:
        return len(self.mask)

    @property
    def midpoint(self) -> datetime:
        return self.start + (self.end - self.start) / 2

    @classmethod
    def build(cls, start: datetime, end: datetime, obs: Observations) -> Self:
        """Build a time slot for a given set of observations."""
        # The main `mask` of the time slot only cares about time, not the type
        # of the observations
        mask = obs.time_mask(start, end)

        # For each type we need to determine where the obs of that type are
        # located within the full obs vector (the type_masks dict), and where
        # they are located within a subset of the full obs vector selected by
        # the main time mask (the type_local dict)
        type_masks = {}
        type_local = {}
        platform_masks = {}
        platform_local = {}

        for t in obs.obs_types:
            # The locations within the full vector are just the indices where
            # the mask for the type within the global vector, and the mask for
            # the time slot within the global vector coincide.
            type_masks[t] = np.intersect1d(mask, obs.type_mask(t))

            # The locations within the time-masked sub-vector are found by
            # matching the index for the given type within the global vector
            # with the same index within the time slot type mask. Then the
            # index of the location where that index occurs in the type mask
            # is the required sub-vector index.
            #
            # That might sound a bit confusing, so maybe an example will help:
            #
            # Let's say we have a vector of 10 observations, and our time
            # slot mask is
            #
            #     mask = [1, 2, 4, 7]
            #
            # which selects the 4 observations at those indices within the
            # full obs vector. Let's say we have two different obs types 'a'
            # and 'b' in the global vector and that they alternate like
            #
            #     ['b', 'a', 'b', 'a', ...]
            #
            # For obs type 'a' our global type mask would be [1, 3, 5, 7, 9],
            # and our time slot type mask for a would be
            #
            #     type_masks['a'] = [1, 7]
            #
            # Looking at each element of `type_masks['a']` in turn we can find
            # the index where that element occurs in `mask`. So, the first
            # element 1 occurs at index 0 in `mask`, and the second element 7
            # occurs at index 3 in `mask`. Hopefully it is clear that the
            # indices [0, 3] are exactly the ones that hold obs type 'a' in
            # the sub-vector formed by indexing the global obs vector with
            # `mask`.
            #
            # Now, there are a multitude of ways of establishing this matchup
            # of indices, but an easy way is to use the np.searchsorted
            # function. This function is designed to find locations where you
            # should insert elements from full_indices into mask such that the
            # sorting of mask is preserved. We don't want it for that, instead
            # we want it for its position finding property, which comes about
            # from the fact that every element of type_masks[t] is known to be
            # an element of mask by construction, and mask contains only unique
            # values, so that insert location is actually the same as 'where is
            # this element of type_masks[t] located in mask'.
            type_local[t] = np.searchsorted(mask, type_masks[t])

        # Same thing for platforms as we did for types.
        for p in obs.platforms:
            platform_masks[p] = np.intersect1d(mask, obs.platform_mask(p))
            platform_local[p] = np.searchsorted(mask, platform_masks[p])

        return cls(
            start, end, mask, type_masks, type_local, platform_masks, platform_local
        )


class Observations:
    """Collection of observations with pre-computed index masks by type."""

    def __init__(
        self,
        observations: list[Observation],
        sigma_trunc: float,
        inflation_factor: float = 1,
    ):
        self._observations = observations

        # Pre-select just the values, and just the errors, as these will
        # be useful during assimilation.
        self._values = np.array([o.value for o in observations])
        self._sigma = np.array([o.sigma for o in observations])
        self._sigma_trunc = sigma_trunc
        self._inflation_factor = inflation_factor

        # Construct a mapping between observation types and masks that
        # select those observations.
        obs_types = np.array([o.obs_type for o in observations])
        self._type_masks: dict[str, np.ndarray] = {
            t: np.where(obs_types == t)[0] for t in np.unique(obs_types)
        }

        # Same thing for obs platforms.
        platforms = np.array([o.platform for o in observations])
        self._platform_masks: dict[str, np.ndarray] = {
            p: np.where(platforms == p)[0] for p in np.unique(platforms)
        }

    @classmethod
    def from_csv(
        cls,
        csv_file_paths: Sequence[str | PathLike[str]],
        sigma_trunc: float,
        inflation_factor: float = 1,
    ) -> Self:
        """
        Load observations from one or more CSV files.

        Each CSV file must have column headings: time, lat, lon,
        obs_platform, obs_type, obs_value, obs_error. The time column
        values should be in the format 'YYYYmmddHHMMSS', the
        obs_platform and obs_type column values should be strings, and
        the remaining column values should be decimal numbers.

        """
        observations = []

        for csv_file_path in csv_file_paths:
            with open(csv_file_path, "r", newline="") as csv_file:
                reader = csv.DictReader(csv_file)
                observations.extend(
                    [
                        Observation(
                            time=datetime.strptime(row["time"], "%Y%m%d%H%M%S"),
                            lat=float(row["lat"]),
                            lon=float(row["lon"]),
                            platform=row["obs_platform"],
                            obs_type=row["obs_type"],
                            value=float(row["obs_value"]),
                            sigma=float(row["obs_error"]),
                        )
                        for row in reader
                    ]
                )
        return cls(observations, sigma_trunc, inflation_factor)

    def __len__(self) -> int:
        return len(self._observations)

    @property
    def values(self) -> np.ndarray:
        """The observation values only."""
        return self._values

    @property
    def error_variances(self) -> np.ndarray:
        """The observation error variances only."""
        return self._inflation_factor * (self._sigma**2 + self._sigma_trunc**2)

    @property
    def lats(self) -> np.ndarray:
        """The observation latitudes in degrees."""
        return np.array([o.lat for o in self._observations])

    @property
    def lons(self) -> np.ndarray:
        """The observation longitudes in degrees."""
        return np.array([o.lon for o in self._observations])

    @property
    def platforms(self) -> list[str]:
        """A list of the unique observation platforms present."""
        return list(self._platform_masks.keys())

    @property
    def obs_types(self) -> list[str]:
        """A list of the unique observation types present."""
        return list(self._type_masks.keys())

    def platform_mask(self, platform: str) -> np.ndarray:
        """Integer index array for a given observation platform."""
        return self._platform_masks[platform]

    def type_mask(self, obs_type: str) -> np.ndarray:
        """Integer index array for a given observation type."""
        return self._type_masks[obs_type]

    def time_mask(self, start: datetime, end: datetime) -> np.ndarray:
        """Integer index array for observations in [start, end)."""
        return np.array(
            [i for i, o in enumerate(self._observations) if start <= o.time < end],
            dtype=np.int64,
        )

    def select_window(self, window: Window) -> Self:
        """Convenience: return a new Observations for the given time window."""
        return self.__class__(
            [self._observations[i] for i in self.time_mask(window.start, window.end)],
            self._sigma_trunc,
            self._inflation_factor,
        )

    def superob(
        self, sphere: Sphere, timeslots: Optional[list[TimeSlot]] = None
    ) -> Self:
        """
        Transform the observations into superobs by averaging the
        observations of each type within each model grid cell and
        timeslot.

        """

        def make_superob(
            time: datetime, obs_type: str, obs_group: list[Observation]
        ) -> Observation:
            values = np.array([o.value for o in obs_group])
            sigmas = np.array([o.sigma for o in obs_group])
            lats = np.array([o.lat for o in obs_group])
            lons = np.array([o.lon for o in obs_group])

            weights = 1.0 / sigmas**2
            sum_weights = np.sum(weights)

            sigma_super = np.sqrt(1 / sum_weights)
            value_super = np.sum(weights * values / sum_weights)
            lat_super = np.sum(weights * lats / sum_weights)

            # A group may straddle 0/360 degrees (e.g. obs at 359.5 and 0.5,
            # whose plain mean would be 180), so average the longitudes as
            # small offsets from one member of the group, then add back and
            # wrap. All members lie within a grid cell of each other so any
            # member will do as the reference.
            lon_offsets = _lon_offset(lons, lons[0])
            lon_super = (lons[0] + np.sum(weights * lon_offsets / sum_weights)) % 360

            return Observation(
                time=time,
                lat=lat_super,
                lon=lon_super,
                platform="superob",
                obs_type=obs_type,
                value=value_super,
                sigma=sigma_super,
            )

        # The superob time only needs to fall within its slot so that time
        # slots can be rebuilt from the superobs; the midpoint is used as it
        # is the time the slot represents.
        superobs = [
            make_superob(slot.midpoint, obs_type, obs_group)
            for (slot, obs_type, _lat_idx, _lon_idx, obs_group) in self._obs_groups(
                sphere, timeslots
            )
        ]

        return self.__class__(superobs, self._sigma_trunc, self._inflation_factor)

    def thin(self, sphere: Sphere, timeslots: Optional[list[TimeSlot]] = None) -> Self:
        """
        Thin the observations by selecting at most one observation of
        each type per model grid cell per timeslot.

        """

        def select_ob(
            lat_idx: int, lon_idx: int, obs_group: list[Observation]
        ) -> Observation:
            """Select the observation closest to the grid point."""
            lat = sphere.lat_degrees[lat_idx]
            lon = sphere.lon_degrees[lon_idx]

            # Using a flat-earth distance, which is good enough within a grid
            # cell (it doesn't really matter which observation we pick anyway).
            # Longitude differences are wrapped, and shrink towards the poles.
            coslat = np.cos(np.deg2rad(lat))
            distance = np.array(
                [
                    np.hypot(o.lat - lat, _lon_offset(o.lon, lon) * coslat)
                    for o in obs_group
                ]
            )
            closest_idx = np.argmin(distance)

            return obs_group[closest_idx]

        thinned_obs = [
            select_ob(lat_idx, lon_idx, obs_group)
            for (_slot, _obs_type, lat_idx, lon_idx, obs_group) in self._obs_groups(
                sphere, timeslots
            )
        ]

        return self.__class__(thinned_obs, self._sigma_trunc, self._inflation_factor)

    def time_slots(
        self, window: Window, slot_length: timedelta
    ) -> dict[datetime, TimeSlot]:
        """
        Build a mapping from valid time to TimeSlot covering the window.

        The valid times are the window start, the window end, and every
        ``slot_length`` in between. Each slot selects the observations
        within half a slot length of its valid time, except that the
        first and last slots are clipped to the window, making them half
        the length of the others. The slots therefore cover exactly the
        window [start, end), so consecutive windows never share an
        observation. An observation at exactly the window end belongs to
        the first slot of the following window.

        """
        if window.length % slot_length:
            raise ValueError(
                f"window length of {window.length} is not a multiple of the "
                f"slot length {slot_length}"
            )

        slots = {}
        half_slot_length = slot_length / 2

        for k in range(window.length // slot_length + 1):
            valid_time = window.start + k * slot_length
            slot_start = max(valid_time - half_slot_length, window.start)
            slot_end = min(valid_time + half_slot_length, window.end)
            slots[valid_time] = TimeSlot.build(slot_start, slot_end, self)

        return slots

    def _obs_groups(
        self, sphere: Sphere, timeslots: Optional[list[TimeSlot]]
    ) -> list[tuple[TimeSlot, str, int, int, list[Observation]]]:
        """
        Group observations by grid cell, timeslot, and observation type.

        """
        if timeslots is None:
            # A single slot selecting every observation, so that the grouping
            # below follows the same path whether or not timeslots are used.
            # Selecting everything makes the local and global indices the same.
            times = [o.time for o in self._observations]
            timeslots = [
                TimeSlot(
                    start=min(times),
                    end=max(times),
                    mask=np.arange(len(self)),
                    type_masks=self._type_masks,
                    type_local=self._type_masks,
                    platform_masks=self._platform_masks,
                    platform_local=self._platform_masks,
                )
            ]

        # Every observation's grid cell is computed once up front.
        lat_idx, lon_idx = nearest_grid_indices(
            self.lons, self.lats, sphere.lon_degrees, sphere.lat_degrees
        )

        groups = []
        for slot in timeslots:
            for obs_type in self.obs_types:
                cells: dict[tuple[int, int], list[Observation]] = {}
                for i in slot.type_masks[obs_type]:
                    cell = (int(lat_idx[i]), int(lon_idx[i]))
                    cells.setdefault(cell, []).append(self._observations[i])
                groups.extend(
                    (slot, str(obs_type), *cell, cells[cell]) for cell in sorted(cells)
                )
        return groups


def _lon_offset(lon, ref):
    """
    Signed longitude difference ``lon - ref`` wrapped into [-180, 180),
    so that e.g. the offset of 0.5 from 359.5 is +1 rather than -359.

    """
    return (lon - ref + 180) % 360 - 180
