"""Spectral damping to eliminate spurious modes."""

from barotropic.transforms import SpecType, Sphere


class SpectralDamping:
    """Damping in spectral space via hyperdiffusion."""

    def __init__(
        self, sphere: Sphere, damping_coefficient: float = 1e-4, damping_order: int = 4
    ) -> None:
        """
        Create a `SpectralDamping` instance that can then be called to
        apply damping to a tendency field.

        Arguments
        ---------

        sphere
            The model's `Sphere` instance, used for Laplacian operator.

        damping_coefficient
            The damping coefficient, the default value is ``1e-4``. A
            damping coefficient of 0 would result in no damping.

        damping_order
            The order of the hyperdiffusion damping term, the default is
            ``4``.
        """
        self.damping = damping_coefficient * (
            (sphere.laplacian / sphere.laplacian[-1]) ** damping_order
        )

    def apply(
        self, spectral_field: SpecType, spectral_field_tendency: SpecType, dt: int
    ) -> None:
        """
        Apply spectral damping to a tendency field.

        Arguments
        ---------

        spectral_field
            The full prognostic spectral field.

        spectral_field_tendency
            The tendency of the full field. This field will be modified
            in-place.

        dt
            The current model time step in seconds.

        """
        coeff = 1.0 / (1.0 + self.damping * dt)
        spectral_field_tendency[:] = coeff * (
            spectral_field_tendency - self.damping * spectral_field
        )
