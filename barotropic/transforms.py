"""Tools for implementing a spectral transform model"""

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray
import shtns  # type: ignore


#: Radius of the Earth in m.
EARTH_RADIUS = 6.371e6

#: Earth's angular velocity in 1/s.
EARTH_ANGULAR_VELOCITY = 7.292e-5

# Type aliases for spectral and gridpoint fields, used when static type
# checking is used.
SpecType = NDArray[np.complex128]
GridType = NDArray[np.float64]


@dataclass(frozen=True)
class Resolution:
    """
    Spectral transform model resolution.

    The model resolution specifies a spectral truncation and a
    corresponding full Gaussian transform grid.

    """

    nlon: int
    nlat: int
    ntrunc: int

    @classmethod
    def from_gaussian_grid_number(cls, n: int) -> Self:
        """
        Construct a resolution from the Gaussian grid number (the number
        of latitude bands between the equator an pole).

        """
        nlat, nlon = n * 2, n * 4
        ntrunc = nlon // 3
        return cls(nlon, nlat, ntrunc)


class Sphere:
    """Spherical harmonic transforms."""

    def __init__(
        self,
        resolution: Resolution,
        radius: float = EARTH_RADIUS,
        omega: float = EARTH_ANGULAR_VELOCITY,
    ) -> None:
        """
        Create a `Sphere` with a given grid and spectral resolution.

        Arguments
        ---------

        resolution
            The resolution for the transforms.

        radius
            The radius of the sphere used in the transforms, the default
            value is defined by the `EARTH_RADIUS` module constant.

        omega
            The rotation rate of the sphere, used only to compute the
            Coriolis parameter on the sphere. The default is defined by
            the `EARTH_ANGULAR_VELOCITY` module constant.

        Raises
        ------
        ValueError
            If the specified resolution is not permitted.

        """
        try:
            self._sht = shtns.sht(
                resolution.ntrunc,
                resolution.ntrunc,
                1,
                shtns.sht_orthonormal + shtns.SHT_NO_CS_PHASE,
                0,
            )
        except ValueError as err:
            raise ValueError(
                f"cannot construct a Sphere with truncation {resolution.ntrunc}"
            ) from err

        try:
            self._sht.set_grid(
                resolution.nlat,
                resolution.nlon,
                # Can probably use sht_gauss here instead if needed
                shtns.sht_quick_init | shtns.SHT_PHI_CONTIGUOUS,
                1e-10,
            )
        except ValueError as err:
            raise ValueError(
                f"cannot construct a Sphere with resolution {str(resolution)}"
            ) from err

        self.radius = radius
        self.lat = np.arcsin(self._sht.cos_theta)
        self.lon = (2.0 * np.pi / self._sht.nphi) * np.arange(self._sht.nphi)
        self.lat_degrees = np.rad2deg(self.lat)
        self.lon_degrees = np.rad2deg(self.lon)
        self.l = self._sht.l
        self.m = self._sht.m

        self.grid_shape = self._sht.spat_shape
        self.spec_shape = (self._sht.nlm,)

        # Define the Laplacian operator in spectral space and its inverse.
        degree = self._sht.l
        self.laplacian = -degree * (degree + 1).astype(np.complex128)
        self.inverse_laplacian = np.zeros_like(self.laplacian)
        self.inverse_laplacian[1:] = 1.0 / self.laplacian[1:]
        self.laplacian /= radius**2
        self.inverse_laplacian *= radius**2

        _, theta = np.meshgrid(self.lon, self.lat)
        #: The corilois parameter in grid space.
        self.coriolis = 2.0 * omega * np.sin(theta)

    def grid_to_spec(self, gridpoint_field: GridType) -> SpecType:
        """Transform a field in grid space to spectral space."""
        return self._sht.analys(gridpoint_field)  # type: ignore

    def spec_to_grid(self, spectral_field: SpecType) -> GridType:
        """Transform a field in spectral space to grid space."""
        return self._sht.synth(spectral_field)  # type: ignore

    def uv_grid_to_vrtdiv_spec(
        self, u_grid: GridType, v_grid: GridType
    ) -> tuple[SpecType, SpecType]:
        """
        Transform vector wind components in grid space to vorticity and
        divergence fields in spectral space.

        """
        vrt_spec, div_spec = self._sht.analys(u_grid, v_grid)  # type: ignore
        factor = self.laplacian * self.radius
        return factor * vrt_spec, factor * div_spec

    def vrtdiv_spec_to_uv_grid(
        self, vrt_spec: SpecType, div_spec: SpecType
    ) -> tuple[GridType, GridType]:
        """
        Transform vorticity and divergence fields in spectral space to
        vector wind components in grid space.

        """
        factor = self.inverse_laplacian / self.radius
        return self._sht.synth(factor * vrt_spec, factor * div_spec)  # type: ignore
