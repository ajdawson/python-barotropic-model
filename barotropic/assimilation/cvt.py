"""
Representations of control variable transforms.

A control variable transform is used to simplify the background error
covariance formulation. Consider the 3D-Var cost function:

    J(dx) = Jb + Jo
          = 0.5 * dx^T B^{-1} dx + 0.5 * (H dx - d)^T R^{-1} (H dx - d)

where dx is the analysis increment, B is the background error covariance
matrix, H is the observation operator, d = y - H(x_b) is the innovation
vector, and R is the observation error covariance matrix.

The evaluation of the Jb term involves the inverse of B, which is a
large dense matrix that is expensive to compute and store. To avoid
this, we decompose B as:

    B = U U^T

and substitute a new control variable chi such that:

    dx = U chi

The Jb term of the cost function then becomes:

    Jb = 0.5 * (U chi)^T (U U^T)^{-1} (U chi)

which simplifies to:

    Jb = 0.5 * chi^T U^T U^{-T} U^{-1} U chi
       = 0.5 * chi^T chi

The cancellation as written assumes U is square and invertible. Both
transforms in this module are square but not invertible: they set the
global mean (l = 0) coefficient of the increment to zero, so B is
singular in that direction and B^{-1} only exists on the subspace of
increments with zero global mean, which is all that dx = U chi can
reach. In general U may also be rectangular, with more control
variables than model variables. The result still holds in both cases:
dx = U chi does not determine chi uniquely, and among all chi giving
the same dx the minimum norm one is chi = U^T (U U^T)^+ dx, where ^+
is the pseudo-inverse, for which chi^T chi is exactly dx^T B^+ dx, the
inverse of B on the subspace that B acts on. Since the minimisation is
free to pick any chi consistent with a given dx and Jb rewards the
smallest, it finds that one anyway.

Thus the transform eliminates the need to invert B. The new cost
function in terms of chi is:

    J(chi) = 0.5 * chi^T chi + 0.5 * (H U chi - d)^T R^{-1} (H U chi - d)

The gradient of J with respect to chi is needed for the minimisation.
Taking the derivative of each term:

    grad_chi Jb = chi

    grad_chi Jo = U^T H^T R^{-1} (H U chi - d)

The gradient of Jo arises from the chain rule. The observation cost
function depends on chi through the composition H(U(chi)). Working
from the inside out:

    1. The gradient of Jo with respect to dx is:

           grad_dx Jo = H^T R^{-1} (H dx - d)

       where H^T is the adjoint of the observation operator.

    2. The gradient with respect to chi requires propagating through
       the transform dx = U chi:

           grad_chi Jo = U^T (grad_dx Jo)

       where U^T is the adjoint of U. This is necessary because chi
       and dx live in different spaces, and the chain rule requires
       the adjoint (transpose) of U to map gradients from model space
       back to control space.

The total gradient is therefore:

    grad_chi J = chi + U^T H^T R^{-1} (H U chi - d)

The adjoint U^T is essential: without it, the gradient cannot be
correctly expressed in terms of the control variable chi. Any
implementation of a control variable transform must provide both the
forward operation U (to compute dx from chi) and the adjoint U^T (to
map cost function gradients back to control space).

"""

from typing import Protocol

import numpy as np

from barotropic.assimilation.interpolation import nearest_grid_indices
from barotropic.assimilation.observations import Observations
from barotropic.transforms import GridType, SpecType, Sphere


class ControlVariableTransform(Protocol):
    """
    Protocol for control variable transforms.

    A control variable transform defines the B matrix via its
    decomposition ``B = U U^T``, by defining the forward (U) and
    adjoint (U^T) operations:

        - forward(chi) computes dx = U(chi)
        - adjoint(dJ) computes U^T(dJ)

    """

    def forward(self, chi: SpecType) -> SpecType: ...

    def adjoint(self, dj: SpecType) -> SpecType: ...


class DiagonalCVT:
    """
    Diagonal control variable transform where B is diagonal, and U is
    an element-wise multiplication by sqrt(B).

    Since the diagonal is real, the forward and adjoint applications are
    identical.

    """

    def __init__(self, spectral_amplitude: np.ndarray):
        """
        Create a diagonal control variable transform.

        Arguments
        ---------

        spectral_amplitude
            An array of real coefficients the same shape as the spectral
            coefficients used in the model, giving the typical amplitude
            of each spectral coefficient in a draw of the background
            error. Obtain it from ``background_error_amplitude``, which
            takes the square root of the variance spectrum.

            This is the same array that ``GridScaledCVT`` takes, so with
            a uniform ``sigma_grid`` the two transforms are equivalent.

        """
        self._amplitude = spectral_amplitude

    def forward(self, chi: SpecType) -> SpecType:
        return chi * self._amplitude

    def adjoint(self, dj: SpecType) -> SpecType:
        return dj * self._amplitude


class GridScaledCVT:
    """
    A control variable transform with spectral correlation and
    grid-space variance.

    The transform is defined as:

        U(chi) = P grid_to_spec( sigma * spec_to_grid( A * chi ) )

    where A is the spectral amplitude and P zeroes the l = 0
    coefficient. A is already zero at l = 0, so the incoming chi cannot
    contribute a global mean. But sigma varies in grid space, and
    multiplying a zero-mean field by a varying sigma generally produces
    a field with a non-zero mean, which grid_to_spec would then deposit
    back into the l = 0 coefficient. Since the global mean vorticity on
    a closed sphere is identically zero, increments must not be able to
    alter it, so P removes that component.

    The adjoint of the transform is

        U^T(dx) = A * spec_to_grid_adjoint( sigma * grid_to_spec_adjoint( P dx ) )

    With the sphere's inner products the transform adjoints are the
    transforms themselves, so this is

        U^T(dx) = A * grid_to_spec( sigma * spec_to_grid( P dx ) )

    and with a uniform sigma U and U^T are the same operation.

    P is an orthogonal projection, and so is self-adjoint. It therefore
    appears at the *start* of the adjoint, because

        (P U)^T = U^T P^T = U^T P

    """

    def __init__(
        self, sphere: Sphere, spectral_amplitude: np.ndarray, sigma_grid: np.ndarray
    ):
        """
        Create a grid-scaled control variable transform.

        Arguments
        ---------

        sphere
            A ``Sphere`` instance representing the model geometry.

        spectral_amplitude
            Diagonal spectral array (shape: spec_shape) giving the
            typical amplitude of each spectral coefficient in a draw of
            the background error. This is an amplitude, not a
            correlation: it is the square root of a variance spectrum,
            applied once in the forward pass and once in the adjoint so
            that ``B = U U^T`` recovers the full variance. Obtain it
            from ``background_error_amplitude``.

            This array sets both the correlation structure, through its
            shape as a function of l, and the overall error level,
            through its calibration to ``sigma_u``. ``sigma_grid`` only
            redistributes that level in grid space.

        sigma_grid
            Grid-space modulation field (shape: grid_shape). A
            dimensionless multiplier on the background error standard
            deviation: a value of 2.0 doubles the background vorticity
            error standard deviation at that gridpoint, compared with a
            uniform sigma of 1.0.

            It should have an area-weighted mean square of 1.0, which
            conserves the globally integrated background error
            variance, so that the overall level is set by the spectral
            amplitude and sigma only redistributes it. Use
            ``latitude_sigma`` or ``obs_density_sigma`` to construct
            this field, both of which apply that normalisation for you.

        """
        self._sphere = sphere
        self._amplitude = spectral_amplitude
        self._sigma = sigma_grid

    def forward(self, chi: SpecType) -> SpecType:
        correlated = chi * self._amplitude
        grid_field = self._sphere.spec_to_grid(correlated)
        scaled = grid_field * self._sigma
        dx = self._sphere.grid_to_spec(scaled)
        dx[0] = 0.0
        return dx

    def adjoint(self, dj: SpecType) -> SpecType:
        dj = dj.copy()
        dj[0] = 0.0
        grid_field = self._sphere.grid_to_spec_adjoint(dj)
        scaled = grid_field * self._sigma
        correlated = self._sphere.spec_to_grid_adjoint(scaled)
        return correlated * self._amplitude


def background_error_spectrum(
    sphere: Sphere, sigma_u: float = 5.0, L: float = 500e3
) -> np.ndarray:
    """
    Calibrated vorticity background error variance spectrum.

    Computes the diagonal B matrix for vorticity in spectral space,
    calibrated so that the implied global mean of u**2 + v**2 equals
    sigma_u**2.

    Arguments
    ---------

    sphere
        A ``Sphere`` instance representing the model geometry.

    sigma_u
        Target background error as the global RMS vector wind error,
        sqrt(mean(u**2 + v**2)), in m/s. The error in each wind
        component is about sigma_u / sqrt(2).

    L
        Correlation length scale of the *streamfunction* error, in
        metres.

        Note that B is the vorticity covariance, and the [l(l+1)/a^2]^2
        factor relating the two sharpens the structure considerably, so
        the vorticity correlation is markedly shorter ranged than L.

    """
    l = sphere.l.astype(np.float64)
    a = sphere.radius

    # Construct a Gaussian correlation function in spectral space, this is a
    # generic spatial smoothing kernel expressed in the spectral domain.
    #
    #     C_l = exp(-l(l+1)*L^2/(2a^2))
    #
    correlation = np.exp(-l * (l + 1) * L**2 / (2 * a**2))

    # We choose to say that the streamfunction error has the above correlation
    # structure. Setting the streamfunction variance to 1 (to be calibrated
    # later), the unscaled power spectra for vorticity and wind are derived
    # from the physical relationships between these quantities, starting with
    # the unscaled power spectrum for streamfunction:
    #
    #     |psi_lm|^2 = C_l
    #
    # we can then derive (unscaled) power spectra for vorticity and wind. For
    # wind this is defined as:
    #
    #    |u_lm|^2 = l(l+1)/a^2 * |psi_lm|^2
    #
    # and for vorticity as:
    #
    #    |zeta_lm|^2 = [l(l+1)/a^2]^2 |psi_lm|^2
    #
    ll1_over_a2 = l * (l + 1) / a**2
    vrt_spectrum = ll1_over_a2**2 * correlation
    wind_spectrum = ll1_over_a2 * correlation

    # Calibrate the vorticity spectrum to the target variance. This is done by
    # computing the variance of the wind spectrum we have derived from the
    # streamfunction spectrum with unit variance, then using this and the
    # requested wind variance to compute a calibration factor. The vorticity
    # spectrum is multiplied by this factor to yield the final spectrum with
    # the correct magnitude. If you were to derive the wind spectrum
    # associated with this vorticity spectrum the variance would be equal to
    # the requested value.
    #
    # The (2l+1) factor accounts for the full set of modes at each degree:
    # m = -l, ..., 0, ..., +l, only half of which are stored (m>=0).
    # Variance is computed across all l-values by selecting the m==0 mode
    # only. This isn't anything special about the m==0 mode, just a convenient
    # way to access all distinct l-values. The wind spectrum is the same for
    # each m-value so this is a strategy to avoid over-counting the
    # contribution of each l-value.
    #
    # The 1/(4*pi) factor converts a sum over spectral coefficients into a
    # spatial variance. The transforms use orthonormal spherical harmonics,
    # for which the integral of Y_lm^2 over the sphere is 1, so Parseval's
    # relation reads
    #
    #     area-weighted mean of f^2 = (1/4pi) * sum_lm |f_lm|^2
    #
    # the sum being over the full set of modes (both signs of m). Without
    # this factor the spectrum is calibrated to 4*pi*sigma_u^2 rather than
    # sigma_u^2, overstating the wind standard deviation by sqrt(4*pi).
    m0 = sphere.m == 0
    sigma2_u_unscaled = np.sum((2 * l[m0] + 1) * wind_spectrum[m0]) / (4.0 * np.pi)
    calibration_factor = sigma_u**2 / sigma2_u_unscaled
    vrt_spectrum *= calibration_factor

    # The global mean vorticity should remain zero, increments should not be
    # able to modify it. This is already guaranteed by the l(l+1) factor in
    # ll1_over_a2, which vanishes at l = 0, so the assignment below changes
    # nothing. It is kept as an explicit statement of the constraint, so that
    # a future change to the spectrum cannot quietly reintroduce a non-zero
    # global mean. GridScaledCVT enforces the same constraint on its output,
    # where the grid-space modulation genuinely can reintroduce a non-zero
    # global mean.
    vrt_spectrum[0] = 0

    return vrt_spectrum


def background_error_amplitude(
    sphere: Sphere, sigma_u: float = 5.0, L: float = 500e3
) -> np.ndarray:
    """
    Spectral amplitude ``sqrt(B)`` of the background error.

    This is the spectral ingredient of a control variable transform, and
    is the same array for every transform in this module: pass it to
    ``DiagonalCVT`` directly, or as the ``spectral_amplitude`` argument to
    ``GridScaledCVT``. With a uniform ``sigma_grid`` the two transforms
    then produce identical increments.

    The square root of the variance spectrum returned by
    ``background_error_spectrum`` is taken because a control variable
    transform defines ``B = U U^T``, so the spectral component of U
    requires the amplitude, not the variance. It is applied once in the
    forward pass and once in the adjoint, recovering the full variance
    spectrum in B.

    No further correction is needed for the half-spectrum storage of the
    spectral coefficients. The cost function
    ``Jb = 0.5 * <chi, chi>`` uses the sphere's spectral inner product,
    which already counts each stored ``m > 0`` coefficient for both the
    ``+m`` and ``-m`` modes it stands for, so a control variable that is
    white with respect to that inner product gives each mode the
    variance in B.

    Arguments
    ---------

    sphere
        A ``Sphere`` instance representing the model geometry.

    sigma_u
        Target background error as the global RMS vector wind error,
        sqrt(mean(u**2 + v**2)), in m/s. The error in each wind
        component is about sigma_u / sqrt(2).

    L
        Correlation length scale in metres.

    """
    return np.sqrt(background_error_spectrum(sphere, sigma_u, L))


def latitude_sigma(sphere: Sphere, midlat_to_tropics_ratio: float = 3.0) -> GridType:
    """
    Latitude-dependent sigma field for ``GridScaledCVT``.

    Returns a dimensionless multiplier on the background error standard
    deviation, varying smoothly with latitude, peaking at +/-45 degrees
    and reaching its minimum at the equator and poles. A value of 2.0
    doubles the background vorticity error standard deviation at that
    gridpoint, compared with a uniform sigma of 1.0.

    The field is normalised to an area-weighted mean square of 1.0,
    which conserves the globally integrated background error variance,
    so ``sigma_u`` remains in sole control of the overall level however
    strong the modulation. Normalisation is a uniform rescaling, so
    ``midlat_to_tropics_ratio`` is preserved exactly.

    Note that the normalisation is a root-mean-square condition, not an
    arithmetic one: the area-weighted mean of sigma itself comes out
    slightly below 1, so sigma = 1 sits a little above the arithmetic
    mean background error rather than exactly at it.

    Why this shape
    --------------

    Background error amplitude scales with the amplitude of the
    variability being forecast: an energetic, strongly varying region
    offers more to get wrong than a quiescent one. So a defensible
    sigma should track the eddy amplitude of the flow.

    Measuring that on the model's own states, as the root mean square
    departure of the wind from its zonal mean (the units sigma_u is
    calibrated in), and normalising each profile by its own maximum,
    for one January 2000 state and two April 2017 states:

        latitude   |sin(2 lat)|   Jan 2000   Apr 02   Apr 03
               0          0.000       0.244    0.243    0.264
              30          0.866       0.667    0.670    0.646
              45          1.000       0.681    0.687    0.749
              60          0.866       0.708    0.692    0.726
              85          0.174       0.358    0.368    0.447

    The eddy wind is smallest in the tropics, peaks in the
    midlatitudes (at 51.6 degrees in all three states, close to the 45
    assumed here) and falls away towards the pole. |sin(2 lat)|
    reproduces that shape, which is what justifies it.

    It is still an idealisation, and it over-suppresses the poles: the
    measured profile only falls to about 0.4 at 85 degrees, where
    |sin(2 lat)| falls to 0.17. It is also fixed in time and
    symmetric between hemispheres, whereas the real eddy field is
    neither. It is meant as a simple, defensible improvement on the
    homogeneous B of ``DiagonalCVT``, not as an accurate error model.

    Note that the usual explanation for large midlatitude forecast
    errors, baroclinic instability, does not apply here: a barotropic
    vorticity model has no stratification and no vertical shear, so
    that mechanism is absent. What remains is the empirical scaling
    with eddy amplitude shown above.

    Arguments
    ---------

    sphere
        A ``Sphere`` instance representing the model geometry.

    midlat_to_tropics_ratio
        The ratio of the sigma value at +/-45 degrees to the value at
        the equator and poles. For example, a value of 3.0 means
        midlatitude background errors are 3 times larger than tropical
        background errors, without changing the globally integrated
        background error variance.

    """
    lat_rad = sphere.lat[:, np.newaxis] * np.ones((1, sphere.grid_shape[1]))
    # |sin(2*lat)| peaks at +/-45 degrees, is zero at equator and poles
    shape = np.abs(np.sin(2 * lat_rad))
    # Scale so that the ratio between peak and trough is midlat_to_tropics_ratio.
    # With shape in [0, 1]: modulation = 1 + (ratio - 1) * shape gives
    # a minimum of 1 and a maximum of ratio.
    modulation = 1.0 + (midlat_to_tropics_ratio - 1.0) * shape
    return normalize_sigma(sphere, modulation)


def obs_density_sigma(
    sphere: Sphere,
    obs: Observations,
    L: float = 500e3,
    sparse_to_dense_ratio: float = 3.0,
) -> GridType:
    """
    Observation-density-based sigma field for ``GridScaledCVT``.

    Returns a dimensionless multiplier on the background error standard
    deviation, larger where observations are sparse and smaller where
    they are dense. A value of 2.0 doubles the background vorticity error
    standard deviation at that gridpoint, compared with a uniform sigma
    of 1.0.

    The observation density is smoothed spectrally using a Gaussian
    with length scale ``L``, then mapped linearly onto the range
    ``[1, sparse_to_dense_ratio]``, with the larger values falling in
    the data voids.

    Why larger where observations are sparse
    ----------------------------------------

    B is the *forecast* error covariance, so the question is where the
    forecast is likely to have gone wrong. Observations answer that.
    The analysis error covariance in a well observed region is small,

        A = (B^-1 + H^T R^-1 H)^-1

    and the next forecast starts from that better analysis, so it
    inherits the smaller error. Where there are no observations the
    forecast has been left to drift since the last time the region was
    seen, and the background error is correspondingly larger. This is
    what operational centres find when they estimate B from an
    ensemble of data assimilations: the largest background error
    variances sit over the data-sparse oceans.

    It is worth being precise about what B is allowed to know. Letting
    B depend on where the observations *are* is legitimate, and an
    ensemble of assimilations captures exactly this dependence. Letting
    it depend on the observed *values* would not be: B is a prior, and
    using the data to build it and then again to fit it would count the
    same information twice. This function only ever looks at
    ``obs.lons`` and ``obs.lats``.

    The observing network is treated as persistent, so the current
    observation locations stand in for the coverage over recent cycles
    that actually shaped the background error. For a network of fixed
    stations and repeated flight tracks that is a fair approximation.

    As with ``latitude_sigma``, the field is normalised to an
    area-weighted mean square of 1.0, which conserves the globally
    integrated background error variance and leaves ``sigma_u`` in sole
    control of the overall level. The normalisation is a uniform
    rescaling, so ``sparse_to_dense_ratio`` is preserved exactly.

    Arguments
    ---------

    sphere
        A ``Sphere`` instance representing the model geometry.

    obs
        Observation set whose locations are used to compute density.

    L
        Smoothing length scale in metres.

    sparse_to_dense_ratio
        The ratio of the sigma value in the least densely observed
        region to the value in the most densely observed region. For
        example, a value of 3.0 means background errors are 3 times
        larger in the data voids than where the observations are
        densest, without changing the globally integrated background
        error variance.

    """
    # Bin observations onto the grid
    iy, ix = nearest_grid_indices(
        obs.lons, obs.lats, sphere.lon_degrees, sphere.lat_degrees
    )

    density = np.zeros(sphere.grid_shape, dtype=np.float64)
    np.add.at(density, (iy, ix), 1.0)

    # Convert counts per gridpoint into a density per unit area. Gaussian
    # grid cells shrink towards the poles, by a factor of about 100 between
    # the equator and the polemost row at N128, so counting per cell would
    # make a uniform observing network appear to thin out with latitude.
    # The spectral smoothing below has unit gain at l = 0, so it integrates
    # over a fixed physical area and this stays well behaved at the poles.
    density /= sphere.area_weights

    # Smooth the density field spectrally using a Gaussian filter
    l = sphere.l.astype(np.float64)
    a = sphere.radius
    gaussian_filter = np.exp(-l * (l + 1) * L**2 / (2 * a**2))

    density_spec = sphere.grid_to_spec(density)
    density_smooth = sphere.spec_to_grid(density_spec * gaussian_filter)

    # Map the smoothed density onto [0, 1], then invert it so that the
    # data voids, not the well observed regions, take the large sigma
    # values, and scale onto [1, sparse_to_dense_ratio]. If every
    # gridpoint has the same density there is nothing to modulate, so
    # fall back to a uniform field.
    d_min = density_smooth.min()
    d_max = density_smooth.max()
    if d_max > d_min:
        shape = (density_smooth - d_min) / (d_max - d_min)
    else:
        shape = np.ones_like(density_smooth)

    modulation = 1.0 + (sparse_to_dense_ratio - 1.0) * (1.0 - shape)

    return normalize_sigma(sphere, modulation)


def normalize_sigma(sphere: Sphere, field: GridType) -> GridType:
    """
    Normalize a sigma field to have an area-weighted mean square of 1.0.

    ``latitude_sigma`` and ``obs_density_sigma`` apply this for you.
    Use it directly when building your own sigma field for
    ``GridScaledCVT``, which expects the normalisation to have been
    done, or when combining two fields. Note that combining should be
    multiplicative rather than additive, because error variance
    propagates multiplicatively through the analysis cycle: the
    analysis step scales it down by the reduction the observations
    achieve, and the forecast step scales it up by the dynamical
    growth.

    This conserves the globally integrated background error variance,
    which keeps the two knobs a user has independent: ``sigma_u`` sets
    the overall level, sigma sets only the distribution. Without it a
    contrast ratio would quietly control the overall level too, so that
    raising ``midlat_to_tropics_ratio`` from 3 to 10 would take the
    global background error from 12 to 37 m/s while ``sigma_u`` sat
    unchanged at 5.

    The mean *square* is normalised, not the mean, because sigma
    multiplies the field and so the variance it produces scales as
    sigma**2. Normalising the mean of sigma would always inflate the
    global variance, because by Jensen's inequality the mean of
    sigma**2 is at least the square of the mean of sigma, with the
    excess growing as the modulation gets stronger. The flip side is
    that the resulting field has an area-weighted mean slightly below
    1, since it is the root mean square that is being set to 1 and not
    the arithmetic mean.

    A uniform rescaling leaves the ratios between grid values
    untouched, so the contrast requested from ``latitude_sigma`` or
    ``obs_density_sigma`` is preserved exactly. Only the level changes.

    The area weighting uses the Gaussian quadrature weights held by the
    sphere, which are the exact area element of the transform grid.

    Arguments
    ---------

    sphere
        A ``Sphere`` instance representing the model geometry.

    field
        A positive grid field (shape: grid_shape) giving the desired
        relative variation of the background error standard deviation.
        Only its shape matters; the overall level is set here.

    """
    weights = sphere.area_weights
    mean_square = np.sum(field**2 * weights) / np.sum(weights)
    return field / np.sqrt(mean_square)
