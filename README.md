# A barotropic vorticity equation model

This is a simple barotropic vorticity equation model implemented in Python.
The model uses the spectral transform method to solve the non-divergent
barotropic vorticity equation on the sphere. The tangent linear and adjoint
formulations are also provided.

I've also bundled my notes on using this modelling system to build a 4D-Var
data assimilation system (for educational purposes) along with the code
required to do so. Though this is not a dedicated teaching resource, it might
be of some interest to others wishing to learn more about data assimilation.
The [introductory notebook](0_introduction.ipynb) explains the scope in a bit
more detail.


## Getting started

### 1. Install the prerequisites

* **Python 3.12 or newer.**
* **[FFTW](https://fftw.org)**, which is required to build the `shtns` package:
  * macOS (Homebrew): `brew install fftw`
  * Debian/Ubuntu: `sudo apt install libfftw3-dev`
  * Fedora: `sudo dnf install fftw-devel`
* **[uv](https://docs.astral.sh/uv/)** (recommended): see the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/), or use `brew install uv` or similar.


### 2. Get the code and install

```bash
git clone https://github.com/ajdawson/python-barotropic-model.git
cd python-barotropic-model
uv sync
```

`uv sync` creates a virtual environment in `.venv`. It installs the
`barotropic` package in editable mode with all its dependencies, plus
Jupyter, matplotlib and netCDF4 for the notebooks. The versions come from
`uv.lock`.


### 3. Run the notebooks

```bash
uv run jupyter lab
```

This opens Jupyter Lab in your browser. Start with
[0_introduction.ipynb](0_introduction.ipynb), which explains more about
the notebooks and suggests how to approach the various topics.

Alternatively, run `source .venv/bin/activate` to activate the environment
and then use `jupyter lab` directly.

### Using pip instead of uv

If you prefer pip, you can set things up with a standard virtual
environment. You still need Python 3.12+ and FFTW from step 1.

```bash
git clone https://github.com/ajdawson/python-barotropic-model.git
cd python-barotropic-model

# Create a virtual environment in .venv and activate it. Activate it again
# in each new terminal before working with the project.
python3 -m venv .venv
source .venv/bin/activate

# Make sure pip is recent enough to support dependency groups (25.1+).
python -m pip install --upgrade pip

# Install the barotropic package (editable) and the notebook dependencies.
python -m pip install -e . --group notebooks

# Start Jupyter Lab.
jupyter lab
```

If you can't upgrade pip to 25.1 or newer, install the notebook
dependencies by name:

```bash
python -m pip install -e . jupyter matplotlib netcdf4
```

Notes:

* `-e` installs the package in editable mode, so changes to the code under
  `barotropic/` take effect without reinstalling. Restart the Jupyter kernel
  to pick them up.
* pip doesn't use `uv.lock`, so it installs the newest compatible versions of
  the dependencies. These may differ from the versions the notebooks were
  tested with.
* If installation fails while building `shtns`, FFTW is usually missing or
  can't be found. Check that it's installed (step 1).


### Using the package without the notebooks

If you only want the model, `uv sync --no-default-groups` or
`python -m pip install -e .` installs just the core dependencies (`numpy`,
`scipy`, `shtns`, `xarray`).


## Model details

Documentation for each model component is in the `docs/` directory:

* [Model description](docs/model_description.md) explains the formulation of the nonlinear model and its numerical solution.
* [Tangent linear model](docs/tangent_linear.md) derives the tangent linear model from the nonlinear model.
* [Adjoint model](docs/adjoint.md) describes how the adjoint model is constructed.
