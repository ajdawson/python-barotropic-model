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

        # Pre-compute the weights that define the inner products in grid and
        # spectral space, see grid_inner_product and spectral_inner_product.
        # Both are the L2 inner product of fields on the sphere. The spherical
        # harmonics are orthonormal and the SHTns analysis is a Gaussian
        # quadrature, so with respect to these inner products synthesis and
        # analysis are exact adjoints of each other. The vector transforms
        # carry a further l(l+1) factor, the squared norm of the vector
        # spherical harmonics.
        gauss_wts = self._sht.gauss_wts()
        gauss_wts_full = np.concatenate([gauss_wts, gauss_wts[::-1]])
        dphi = 2.0 * np.pi / self._sht.nphi
        #: The area element of each gridpoint, in steradians.
        #:
        #: These are the Gaussian quadrature weights of the latitude rows
        #: multiplied by the longitude spacing, so they sum to 4*pi and
        #: integrate a grid field exactly up to the spectral truncation.
        #: Use them, rather than cos(latitude), whenever a grid field needs
        #: to be integrated or area-averaged over the sphere:
        #:
        #:     integral = np.sum(field * sphere.area_weights)
        #:     mean = integral / np.sum(sphere.area_weights)
        #:
        #: They also define the grid inner product, see
        #: `grid_inner_product`.
        self.area_weights = (
            gauss_wts_full[:, np.newaxis] * np.ones((1, self._sht.nphi)) * dphi
        )
        # SHTns stores only the m >= 0 spectral coefficients of a real field,
        # each m > 0 coefficient standing for both the +m and -m modes, so it
        # counts twice in the spectral inner product.
        self._m_weight = np.where(self.m == 0, 1.0, 2.0)
        self._sqrt_m_weight = np.sqrt(self._m_weight)
        self._ll1 = degree * (degree + 1).astype(np.complex128)
        self._ll1[0] = 1.0  # avoid division by zero for l=0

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
        # SHTns works on the unit sphere, so the vector analysis of the winds
        # returns the streamfunction and velocity potential divided by the
        # radius, psi / a and chi / a. Vorticity and divergence are the
        # Laplacians of psi and chi, so multiply by the Laplacian and the radius.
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
        # The inverse Laplacian gives the streamfunction and velocity potential,
        # psi and chi. SHTns works on the unit sphere, so divide them by the
        # radius before the vector synthesis to get the winds on a sphere of
        # radius a.
        factor = self.inverse_laplacian / self.radius
        return self._sht.synth(factor * vrt_spec, factor * div_spec)  # type: ignore

    def grid_to_spec_adjoint(self, adjoint_spectral_field: SpecType) -> GridType:
        """
        Adjoint of grid_to_spec with respect to the grid and spectral
        inner products.

        The analysis is a Gaussian quadrature of the grid field against
        the orthonormal spherical harmonics, so its adjoint is synthesis.

        """
        return self._sht.synth(adjoint_spectral_field)  # type: ignore

    def spec_to_grid_adjoint(self, adjoint_grid_field: GridType) -> SpecType:
        """
        Adjoint of spec_to_grid with respect to the spectral and grid
        inner products.

        Synthesis sums the orthonormal spherical harmonics, so its
        adjoint is the analysis, for any grid field and not only for
        band-limited ones.

        """
        return self._sht.analys(adjoint_grid_field)  # type: ignore

    def uv_grid_to_vrtdiv_spec_adjoint(
        self, adj_vrt_spec: SpecType, adj_div_spec: SpecType
    ) -> tuple[GridType, GridType]:
        """
        Adjoint of uv_grid_to_vrtdiv_spec.

        Given adjoint variables in spectral space (for vorticity and
        divergence), produce adjoint variables in grid space (for u
        and v wind components).

        """
        # The forward operation is the vector analysis followed by multiplication
        # by laplacian * radius. The vector analysis is a quadrature against the
        # vector spherical harmonics divided by their squared norm l(l+1), so its
        # adjoint is the vector synthesis divided by l(l+1). The real diagonal
        # factor is its own adjoint.
        factor = self.laplacian * self.radius / self._ll1
        return self._sht.synth(factor * adj_vrt_spec, factor * adj_div_spec)  # type: ignore

    def vrtdiv_spec_to_uv_grid_adjoint(
        self, adj_u_grid: GridType, adj_v_grid: GridType
    ) -> tuple[SpecType, SpecType]:
        """
        Adjoint of vrtdiv_spec_to_uv_grid.

        Given adjoint variables in grid space (for u and v wind
        components), produce adjoint variables in spectral space
        (for vorticity and divergence).

        """
        # The forward operation is multiplication by inverse_laplacian / radius
        # followed by the vector synthesis. The adjoint of the vector synthesis is
        # a quadrature against the vector spherical harmonics, which is the vector
        # analysis multiplied by their squared norm l(l+1). The real diagonal
        # factor is its own adjoint.
        adj_vrt_spec, adj_div_spec = self._sht.analys(adj_u_grid, adj_v_grid)
        factor = self._ll1 * self.inverse_laplacian / self.radius
        return factor * adj_vrt_spec, factor * adj_div_spec

    def embed_spec_in_real(self, x: SpecType) -> GridType:
        """
        Embed a spectral field in the real numbers.

        This embedding is useful if you need to pass a vector of
        spectral coefficients to some external numerical solver or
        optimizer that is expecting real numbers.

        The embedding preserves the inner product: the dot product of
        two embedded fields is their spectral inner product. This is
        why the m > 0 coefficients are scaled by sqrt(2), and why the
        same embedding is correct for both fields and gradients. It
        also ensures that components that are not independent (the
        imaginary parts of the m=0 modes) are not present in the
        embedding vector.

        """
        scaled = self._sqrt_m_weight * x
        real_parts = np.real(scaled)
        imag_parts = np.imag(scaled[self.m > 0])
        return np.concatenate([real_parts, imag_parts])

    def extract_spec_from_real(self, z: GridType) -> SpecType:
        """
        Extract a vector of spectral coefficients from a real embedding.

        The real embedding omits components of the complex spectral
        coefficients that are not independent, this extractor ensures
        complex coefficients are fully recovered from the real space.

        """
        ncoeffs = self._sht.nlm
        real_parts = z[:ncoeffs]
        imag_parts = z[ncoeffs:]
        x = np.zeros(self.spec_shape, dtype=np.complex128)
        x.real = real_parts
        x.imag[self.m > 0] = imag_parts
        return x / self._sqrt_m_weight

    def grid_inner_product(self, f: GridType, g: GridType) -> float:
        """
        Area-weighted grid inner product sum(area_weights * f * g).

        This is the integral of f * g over the unit sphere, exact for
        band-limited fields.

        """
        return np.sum(self.area_weights * f * g)

    def spectral_inner_product(self, x: SpecType, y: SpecType) -> float:
        """
        Spectral inner product Re(sum(w * x * conj(y))), where w is 1
        for m = 0 and 2 for m > 0.

        The weight counts each stored m > 0 coefficient for both the +m
        and -m modes it stands for, so by Parseval's relation this
        equals the grid inner product of the synthesised fields.

        """
        return np.sum(self._m_weight * x * np.conj(y)).real

    def spectral_norm(self, x: SpecType) -> float:
        """
        Norm induced by the spectral inner product, the L2 norm of the
        field over the unit sphere.

        """
        return np.sqrt(self.spectral_inner_product(x, x))
