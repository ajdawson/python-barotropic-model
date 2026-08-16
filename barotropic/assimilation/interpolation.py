import numpy as np


def compute_weights_geo(lon_obs, lat_obs, lon_grid, lat_grid):
    # The fractional indices are already in range: x_obs is wrapped into
    # [0, nx) and y_obs is clamped into [0, ny - 1].
    x_obs, y_obs = geo_to_grid(lon_obs, lat_obs, lon_grid, lat_grid)

    return compute_weights_vectorized(x_obs, y_obs, (len(lat_grid), len(lon_grid)))


def geo_to_grid(lon_obs, lat_obs, lon_grid_1d, lat_grid_1d):
    """
    Convert geographic coordinates to fractional grid indices.

    The longitude grid is assumed to be regular and to span the full
    circle, so the returned x indices are wrapped into [0, nx) and any
    longitude convention (e.g. [-180, 180) or [0, 360)) is accepted. The
    latitude grid may be irregular (e.g. Gaussian) and ordered either
    way, the y index is linear in latitude between neighbouring rows.
    Points poleward of the outermost rows are clamped onto them.

    """
    nx = len(lon_grid_1d)
    ny = len(lat_grid_1d)

    dlon = 360.0 / nx
    x_obs = ((lon_obs - lon_grid_1d[0]) % 360.0) / dlon
    # Floating point rounding in the modulo can produce exactly nx for
    # longitudes a hair below the first grid longitude, wrap these to 0.
    x_obs = np.where(x_obs >= nx, x_obs - nx, x_obs)

    # np.interp needs increasing sample points, and the model grid runs
    # north to south, so flip it when necessary. np.interp also clamps
    # points outside the grid onto the outermost rows.
    rows = np.arange(ny, dtype=np.float64)
    if lat_grid_1d[0] > lat_grid_1d[-1]:
        y_obs = np.interp(lat_obs, lat_grid_1d[::-1], rows[::-1])
    else:
        y_obs = np.interp(lat_obs, lat_grid_1d, rows)

    return x_obs, y_obs


def nearest_grid_indices(lon_obs, lat_obs, lon_grid_1d, lat_grid_1d):
    """
    Indices (j, i) of the grid point nearest to each location.

    Longitude wraps around at 360 degrees, and locations poleward of the
    outermost grid latitudes map onto the outermost rows. The fractional
    y index is linear in latitude between neighbouring rows, so rounding
    it selects the nearest row even on an irregular (Gaussian) grid.
    Locations exactly halfway between two rows (e.g. on the equator of a
    Gaussian grid) round to the even row index.

    """
    x_obs, y_obs = geo_to_grid(lon_obs, lat_obs, lon_grid_1d, lat_grid_1d)
    j_idx = np.round(y_obs).astype(int)
    i_idx = np.round(x_obs).astype(int) % len(lon_grid_1d)
    return j_idx, i_idx


def compute_weights_vectorized(x_obs, y_obs, grid_shape):
    """
    Computes indices and weights for N observations.

    The x (longitude) direction is periodic with period ``nx``, so
    points between the last grid column and the first are interpolated
    between those two columns. The y (latitude) direction is not, and
    y_obs must lie in [0, ny - 1].

    Returns array shapes:
      - indices: (4, N_obs) flattened indices into the (ny, nx) grid
      - weights: (4, N_obs)
    """
    ny, nx = grid_shape

    i0 = np.floor(x_obs).astype(int)
    # A point exactly on the last row uses the cell below it with dy = 1,
    # so that the row above (which doesn't exist) gets no weight.
    j0 = np.minimum(np.floor(y_obs).astype(int), ny - 2)
    j1 = j0 + 1

    dx = x_obs - i0
    dy = y_obs - j0

    i0 = i0 % nx
    i1 = (i0 + 1) % nx

    # Flattened indices into the (ny, nx) grid of the 4 corners: shape (4, N_obs)
    # Rows correspond to: [BL, BR, TL, TR]
    flat_indices = np.stack([j0 * nx + i0, j0 * nx + i1, j1 * nx + i0, j1 * nx + i1])

    # Stack corner weights: shape (4, N_obs)
    weights = np.stack(
        [
            (1 - dx) * (1 - dy),  # BL
            dx * (1 - dy),  # BR
            (1 - dx) * dy,  # TL
            dx * dy,  # TR
        ]
    )

    return flat_indices, weights


def bilinear_interp(psi_grid, flat_indices, weights):
    """
    H: Grid (Ny, Nx) -> Obs Vector (N_obs,)
    Completely loopless using advanced indexing into the flattened grid.
    """
    # Extract values at all 4 corners for all N_obs simultaneously -> shape
    # (4, N_obs). ravel() is a view for the C-contiguous grids SHTns returns.
    corner_values = psi_grid.ravel()[flat_indices]

    # Element-wise multiply by weights and sum across the 4 corners -> shape (N_obs,)
    y_obs = np.sum(corner_values * weights, axis=0)

    return y_obs


def bilinear_interp_adjoint(delta_y, flat_indices, weights, grid_shape):
    """
    H^T: Obs Vector (N_obs,) -> Grid (Ny, Nx)
    Completely loopless using np.add.at on the flattened grid.

    This is the transpose of bilinear_interp, its adjoint with respect
    to the unweighted grid inner product. BilinearInterpolator.adjoint
    builds on it to give the adjoint with respect to the sphere's
    area-weighted grid inner product.
    """
    Ny, Nx = grid_shape

    # Broadcast delta_y across the 4 corners -> shape (4, N_obs)
    weighted_sensitivities = weights * delta_y

    # Flatten grid for 1D accumulation
    dJ_dgrid_flat = np.zeros(Ny * Nx, dtype=np.float64)

    # Scatter-add all (4 * N_obs) values in a single C-optimized operation
    np.add.at(dJ_dgrid_flat, flat_indices.ravel(), weighted_sensitivities.ravel())

    return dJ_dgrid_flat.reshape(grid_shape)
