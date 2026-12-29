"""Integration tests for idealized test case."""

from datetime import timedelta

import numpy as np

from barotropic.damping import SpectralDamping
from barotropic.initialization import barotropic_decay
from barotropic.integration import run_with_history_encoded
from barotropic.io import XOutputEncoder
from barotropic.model import Model
from barotropic.transforms import Resolution, Sphere


def test_barotropic_decay_gfdl():
    """
    Run an idealized test case of barotropic decay and validate that:

      1. It runs to completion
      2. It outputs finite values at all times
      3. The output dataset has the expected structure

    """
    # Setup and run the idelaized test case for 8 days, writing output every
    # 24 hours
    resolution = Resolution.from_gaussian_grid_number(32)
    sphere = Sphere(resolution)
    damping = SpectralDamping(sphere)
    initial_condition = barotropic_decay(sphere)
    time_step = timedelta(seconds=1200)
    model = Model(sphere, time_step, damping=damping)
    model.initialize_grid(initial_condition)
    run_time = timedelta(days=8)
    snapshot_interval = timedelta(days=1)
    output_encoder = XOutputEncoder(sphere)

    output = run_with_history_encoded(
        output_encoder,
        model,
        run_time,
        snapshot_interval,
    )

    print()
    print(output)

    # Validate dim, coords, data variables
    assert set(output.dims) == {"time", "lat", "lon", "spec_index"}
    assert set(output.coords) == {"time", "lat", "lon", "spec_index", "l", "m"}
    assert set(output.data_vars) == {
        "vrt_spec",
        "vrt_grid",
        "psi_grid",
        "u_grid",
        "v_grid",
    }

    # Validate dim sizes
    assert output.sizes["time"] == run_time // snapshot_interval + 1
    assert output.sizes["lat"] == resolution.nlat
    assert output.sizes["lon"] == resolution.nlon
    assert output.sizes["spec_index"] == sphere.l.size

    # Validate coord dims
    assert output["time"].dims == ("time",)
    assert output["lat"].dims == ("lat",)
    assert output["lon"].dims == ("lon",)
    assert output["spec_index"].dims == ("spec_index",)
    assert output["l"].dims == ("spec_index",)
    assert output["m"].dims == ("spec_index",)

    # Validate data varriable dims
    assert output["vrt_grid"].dims == ("time", "lat", "lon")
    assert output["psi_grid"].dims == ("time", "lat", "lon")
    assert output["u_grid"].dims == ("time", "lat", "lon")
    assert output["v_grid"].dims == ("time", "lat", "lon")
    assert output["vrt_spec"].dims == ("time", "spec_index")

    # Check all data values are finite (and not NaN)
    assert all(np.isfinite(output[v]).all() for v in output.data_vars)
