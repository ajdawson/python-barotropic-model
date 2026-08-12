"""Spectral damping to eliminate spurious modes."""

from datetime import timedelta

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
        self, spectral_field: SpecType, spectral_field_tendency: SpecType, dt: timedelta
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
            The current model time step.

        """
        coeff = 1.0 / (1.0 + self.damping * dt.total_seconds())
        spectral_field_tendency[:] = coeff * (
            spectral_field_tendency - self.damping * spectral_field
        )

    def apply_adjoint(
        self,
        adj_spectral_field: SpecType,
        adj_spectral_field_tendency: SpecType,
        dt: timedelta,
    ) -> None:
        """
        Adjoint of the spectral damping operation.

        Arguments
        ---------

        adj_spectral_field
            The adjoint of the prognostic spectral field. Modified
            in-place to accumulate the contribution from damping.

        adj_spectral_field_tendency
            The adjoint of the tendency. Modified in-place.

        dt
            The current model time step.

        """
        coeff = 1.0 / (1.0 + self.damping * dt.total_seconds())
        adj_spectral_field[:] -= coeff * self.damping * adj_spectral_field_tendency
        adj_spectral_field_tendency[:] = coeff * adj_spectral_field_tendency


#: A special sentinel value that can be used as default value whenever
#: a spectral damping argument wants a default value that represents a
#: default instance of SpectralDamping.
DEFAULT_SPECTRAL_DAMPING = object()


def resolve_damping(
    damping: SpectralDamping | None, sphere: Sphere
) -> SpectralDamping | None:
    """
    Resolve a damping argument to either a concrete instance or None.

    This allows models to use the DEFAULT_SPECTRAL_DAMPING sentinel
    value as the default value for a spectral damping argument, and use
    this function to convert the sentinel value to a real instance.

    """
    if damping is DEFAULT_SPECTRAL_DAMPING:
        return SpectralDamping(sphere)

    return damping
