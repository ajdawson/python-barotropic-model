from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from barotropic.io import PerturbationState, State
from barotropic.time import Window
from barotropic.transforms import GridType, SpecType, Sphere

# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------


def data_dir() -> Path:
    module_path = Path(__file__)
    return module_path.parent / "data"


def load_reanalysis(gaussian_grid_number: int, dt: datetime) -> xr.Dataset:
    """Load reanalysis data on the model grid."""
    return _load_file(gaussian_grid_number, dt, "ncep")


def load_analysis(gaussian_grid_number: int, dt: datetime) -> xr.Dataset:
    """Load a model initial condition."""
    return _load_file(gaussian_grid_number, dt, "ics")


def select_obs_files(obs_window: Window) -> list[Path]:
    """
    Returns a list of paths to observation files that may contain
    observations for the given window.

    The files may also contain observations from times outside
    the window.

    """
    # Observation files are distributed into files by synoptic hour where they
    # were created. We want to take the files from the one prior to the window
    # start (if the window was on a synoptic hour then that one will do, so
    # actually closest earlier or same time). Likewise for the end of the
    # window, closest later or same time.

    # Just round to nearest 6 hours, down for start and up for end
    interval = timedelta(hours=6)
    first_timestamp = _round_datetime(obs_window.start, interval, _Direction.DOWN)
    last_timestamp = _round_datetime(obs_window.end, interval, _Direction.UP)

    selected_files = [
        data_dir() / "obs" / f"obs.{dt.strftime('%Y%m%d%H')}.csv"
        for dt in _datetime_range(first_timestamp, last_timestamp, interval)
    ]

    missing_files = [obs_file for obs_file in selected_files if not obs_file.exists()]

    if missing_files:
        raise FileNotFoundError(
            f"the following files required to cover the observation window "
            f"{obs_window.start} to {obs_window.end} were not found: "
            f"{', '.join(str(path) for path in missing_files)}"
        )

    return selected_files


def _load_file(gaussian_grid_number: int, dt: datetime, directory: str) -> xr.Dataset:
    timestamp = dt.strftime("%Y%m%d%H")
    file_path = data_dir() / directory / f"f{gaussian_grid_number}_{timestamp}.nc"

    if not file_path.exists():
        raise FileNotFoundError(f"required file {file_path} does not exist")

    return xr.open_dataset(file_path)


def _datetime_range(
    start: datetime,
    end: datetime,
    interval: timedelta,
) -> Generator[datetime, None, None]:
    """
    A range of datetimes from ``start`` to ``end``, in steps of
    of ``interval``. The range will include ``end`` provided that
    ``interval`` allows it.

    """
    current = start

    while current <= end:
        yield current
        current += interval


def _round_datetime(
    dt: datetime, interval: timedelta, direction: _Direction
) -> datetime:
    """
    Round a datetime to the nearest given interval in a specified
    direction.

    """
    midnight = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    elapsed = dt - midnight
    intervals = elapsed // interval
    rounded = midnight + intervals * interval

    if direction == _Direction.DOWN or rounded == dt:
        return rounded

    return rounded + interval


class _Direction(Enum):
    """A rounding direction for rounding datetimes"""

    DOWN = "down"
    UP = "up"


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------

LON_LABEL = "longitude [degrees east]"
LAT_LABEL = "latitude [degrees north]"

SPEED_LEVELS = np.arange(0, 61, 5)
PSI_LEVELS = np.arange(-9, 10) * 1e7


def plot_psi_wind(
    sphere: Sphere,
    increment: PerturbationState | SpecType,
    title: str,
    *,
    ax=None,
    normalize: bool = False,
    levels=None,
    limit: float | None = None,
    vector_scale: float | None = None,
    quiverkey: bool = False,
):
    """
    Plot an increment as streamfunction (shading) and wind (vectors).

    ``increment`` is a `PerturbationState` or a spectral vorticity
    increment. With ``normalize`` the streamfunction is divided by its
    peak value and the wind by its peak speed, so only the pattern is
    shown. Otherwise ``levels`` (or a symmetric ``limit``) and
    ``vector_scale`` can fix the colour scale and arrow lengths so that
    several increments can be compared directly, and ``quiverkey`` adds
    a 10 m/s reference arrow.

    Returns the axes plotted on.

    """
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)

    if not isinstance(increment, PerturbationState):
        increment = PerturbationState.from_spec(sphere, increment)

    dpsi, du, dv = increment.dpsi_grid, increment.du_grid, increment.dv_grid

    if normalize:
        dpsi = dpsi / np.abs(dpsi).max()
        peak_speed = np.hypot(du, dv).max()
        du, dv = du / peak_speed, dv / peak_speed
        if vector_scale is None:
            vector_scale = 30

    if levels is None:
        if limit is None:
            limit = np.abs(dpsi).max()
        levels = MaxNLocator(nbins=12, symmetric=True).tick_values(-limit, limit)

    fill = ax.contourf(
        sphere.lon_degrees,
        sphere.lat_degrees,
        dpsi,
        levels=levels,
        cmap="RdBu_r",
        extend="both",
    )

    # Every third vector, so the arrows can be told apart
    step = 3
    arrows = ax.quiver(
        sphere.lon_degrees[::step],
        sphere.lat_degrees[::step],
        du[::step, ::step],
        dv[::step, ::step],
        scale=vector_scale,
        width=0.0015,
    )
    if quiverkey:
        ax.quiverkey(arrows, 0.97, 1.03, 10, "10 m s$^{-1}$", labelpos="W")

    _label_axes(ax, title)

    # Label every other level, including zero
    ticks = levels[(len(levels) // 2) % 2 :: 2]
    ax.figure.colorbar(
        fill,
        cax=_colorbar_axes(ax),
        ticks=ticks,
        format=ScalarFormatter(useMathText=True),
        label=(
            "streamfunction increment (normalised)"
            if normalize
            else "streamfunction increment [m$^2$ s$^{-1}$]"
        ),
    )

    return ax


def plot_speed_psi(
    sphere: Sphere,
    state: State,
    title: str,
    *,
    ax=None,
    speed_levels=SPEED_LEVELS,
    psi_levels=PSI_LEVELS,
):
    """
    Plot a model state as wind speed (shading) and streamfunction
    (contours). The default levels are fixed so that different states
    can be compared directly.

    Returns the axes plotted on.

    """
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)

    speed_fill = ax.contourf(
        sphere.lon_degrees,
        sphere.lat_degrees,
        _wind_speed(state),
        levels=speed_levels,
        cmap="YlGnBu",
        extend="max",
    )
    psi_lines = ax.contour(
        sphere.lon_degrees,
        sphere.lat_degrees,
        state.psi_grid,
        levels=psi_levels,
        colors="k",
        linewidths=0.8,
    )
    ax.clabel(psi_lines, fmt=_format_psi, fontsize=8)

    _label_axes(ax, title)
    ax.figure.colorbar(
        speed_fill, cax=_colorbar_axes(ax), label="wind speed [m s$^{-1}$]"
    )

    return ax


def plot_map(
    sphere: Sphere,
    field: GridType,
    title: str | None = None,
    *,
    ax=None,
    normalize: bool = False,
    clip: float = 1.0,
    centre: float | None = 0.0,
    cmap: str = "RdBu_r",
    central_lon: float = 180,
    lat_range: tuple[float, float] = (-90, 90),
    zoom: tuple[tuple[float, float], tuple[float, float]] | None = None,
    colorbar_label: str | None = None,
):
    """
    Plot a grid field as a map.

    The colour scale depends on ``centre``:

    * 0 (the default) gives a scale symmetric about zero, for signed
      fields. Setting ``clip`` below 1 saturates the colour scale at
      that fraction of the peak, to bring out weak features.
    * Any other value gives a scale that diverges about that value
      without being symmetric, for positive fields such as a scaling
      factor about 1.
    * None gives a scale from zero to the maximum, for non-negative
      fields.

    With ``normalize`` the field is divided by its peak absolute value.
    ``central_lon`` is the longitude at the centre of the map and
    ``lat_range`` the latitudes shown. ``zoom``, given as
    ((lon_min, lon_max), (lat_min, lat_max)), zooms in on part of the
    globe instead.

    Returns the axes plotted on.

    """
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 3.6) if zoom is None else (6, 4.5))

    if normalize:
        field = field / np.abs(field).max()

    mesh, ticks = _draw_map(
        ax,
        sphere,
        field,
        title,
        clip=clip,
        centre=centre,
        cmap=cmap,
        central_lon=central_lon,
        lat_range=lat_range,
        zoom=zoom,
    )
    ax.figure.colorbar(
        mesh,
        ax=ax,
        shrink=0.9,
        ticks=ticks,
        format=None if ticks is None else "%.2f",
        extend="both" if clip < 1.0 else "neither",
        label=colorbar_label,
    )

    return ax


def plot_map_panels(
    sphere: Sphere,
    fields: list[GridType],
    titles: list[str],
    *,
    suptitle: str | None = None,
    jets: State | list[State] | None = None,
    region_mask: GridType | None = None,
    ncols: int = 1,
    panel_width: float | None = None,
    common_scale: bool = True,
    centre: float | None = 0.0,
    cmap: str = "RdBu_r",
    central_lon: float = 180,
    lat_range: tuple[float, float] = (-90, 90),
    colorbar_label: str = "vorticity [s$^{-1}$]",
):
    """
    Plot several grid fields as maps in a grid of panels, either with one
    colour scale shared by all panels or a separate scale for each panel.

    ``jets`` is a state, or a list of states with one for each field,
    whose 30 m/s wind speed contour is drawn in grey for reference.
    ``region_mask`` is a mask whose 0.5 contour is drawn in black on
    every panel. ``centre``, ``cmap``, ``central_lon`` and ``lat_range``
    are as for `plot_map`.

    """
    if isinstance(jets, State):
        jets = [jets] * len(fields)

    if panel_width is None:
        panel_width = 10 if ncols == 1 else 7

    nrows = int(np.ceil(len(fields) / ncols))
    # The map takes up roughly three quarters of the width of each panel,
    # with space for the title and tick labels
    lat_extent = lat_range[1] - lat_range[0]
    panel_height = 0.75 * panel_width * lat_extent / 360 + 0.7
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(panel_width * ncols, panel_height * nrows + 0.5),
        constrained_layout=True,
        squeeze=False,
    )

    if centre is None:
        common_vmax = max(f.max() for f in fields)
    else:
        common_vmax = max(np.abs(f - centre).max() for f in fields)

    for k, (ax, field, title) in enumerate(zip(axes.flat, fields, titles)):
        mesh, _ = _draw_map(
            ax,
            sphere,
            field,
            None,
            centre=centre,
            cmap=cmap,
            central_lon=central_lon,
            lat_range=lat_range,
            vmax=common_vmax if common_scale else None,
        )
        ax.set_title(title, fontsize=10)

        if jets is not None:
            lon, speed = _recentre(sphere, _wind_speed(jets[k]), central_lon)
            ax.contour(
                lon,
                sphere.lat_degrees,
                speed,
                levels=[30],
                colors="0.4",
                linewidths=0.8,
            )

        if region_mask is not None:
            lon, mask = _recentre(sphere, region_mask, central_lon)
            ax.contour(
                lon,
                sphere.lat_degrees,
                mask,
                levels=[0.5],
                colors="k",
                linewidths=1.5,
            )

        if not common_scale:
            fig.colorbar(mesh, ax=ax, label=colorbar_label)

    for ax in axes.flat[len(fields) :]:
        ax.set_visible(False)

    if common_scale:
        fig.colorbar(mesh, ax=axes, shrink=0.9, label=colorbar_label)

    if suptitle:
        fig.suptitle(suptitle)

    plt.show()


def _draw_map(
    ax,
    sphere: Sphere,
    field: GridType,
    title: str | None,
    *,
    clip: float = 1.0,
    centre: float | None = 0.0,
    cmap: str = "RdBu_r",
    central_lon: float = 180,
    lat_range: tuple[float, float] = (-90, 90),
    zoom: tuple[tuple[float, float], tuple[float, float]] | None = None,
    vmax: float | None = None,
):
    """
    Draw a grid field on a map, returning the mesh and the colour bar
    ticks to use (None to let matplotlib choose).

    """
    ticks = None

    if centre is None:
        scale = {"vmin": 0, "vmax": field.max() if vmax is None else vmax}
    elif centre == 0.0:
        limit = np.abs(field).max() * clip if vmax is None else vmax
        scale = {"vmin": -limit, "vmax": limit}
    else:
        # The scale must not be forced symmetric about the centre, since
        # that would imply values beyond the field's range are meaningful.
        # A two-slope norm compresses whichever side has the smaller range,
        # so name the ticks explicitly rather than let matplotlib guess.
        scale = {
            "norm": TwoSlopeNorm(vcenter=centre, vmin=field.min(), vmax=field.max())
        }
        ticks = [field.min(), (field.min() + centre) / 2, centre, field.max()]

    lon, field = _recentre(sphere, field, central_lon)
    mesh = ax.pcolormesh(
        lon, sphere.lat_degrees, field, cmap=cmap, shading="nearest", **scale
    )

    ax.set_aspect("equal")
    if zoom is None:
        west_lon = central_lon - 180
        xticks = np.arange(west_lon, west_lon + 361, 60)
        ax.set_xticks(xticks, [f"{t % 360 if t > 360 else t:.0f}" for t in xticks])
        ax.set_ylim(lat_range)
        ax.set_yticks(np.arange(lat_range[0], lat_range[1] + 1, 30))
    else:
        ax.set_xlim(zoom[0])
        ax.set_ylim(zoom[1])

    _label_axes(ax, title)

    return mesh, ticks


def _recentre(
    sphere: Sphere, field: GridType, central_lon: float
) -> tuple[np.ndarray, GridType]:
    """
    Reorder the longitudes of a grid field so the map runs from
    central_lon - 180 to central_lon + 180, and repeat the first
    longitude at the end so the map has no gap at its right-hand edge.

    """
    west_lon = central_lon - 180
    lon = (sphere.lon_degrees - west_lon) % 360 + west_lon
    order = np.argsort(lon)
    lon = np.append(lon[order], lon[order][0] + 360)
    field = field[:, order]
    field = np.concatenate([field, field[:, :1]], axis=1)
    return lon, field


def _label_axes(ax, title: str | None) -> None:
    """
    Set the title and the longitude and latitude axis labels, labelling
    only the outer axes of a grid of subplots.

    """
    if title is not None:
        ax.set_title(title)
    subplotspec = ax.get_subplotspec()
    if subplotspec is None or subplotspec.is_last_row():
        ax.set_xlabel(LON_LABEL)
    if subplotspec is None or subplotspec.is_first_col():
        ax.set_ylabel(LAT_LABEL)


def _colorbar_axes(ax):
    """
    Axes for a colour bar, at the same position relative to each plot so
    that the colour bars of stacked plots line up even though their tick
    labels have different widths.

    """
    return ax.inset_axes([1.05, 0, 0.02, 1])


def _format_psi(value: float) -> str:
    """Label streamfunction contours as multiples of 1e7 m2 s-1."""
    multiple = round(value / 1e7, 1)
    if multiple == 0:
        return "0"
    return rf"${multiple:g} \times 10^{{7}}$"


def _wind_speed(state: State) -> GridType:
    return np.hypot(state.u_grid, state.v_grid)
