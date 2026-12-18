# A barotropic vorticity equation model

This is a simple barotropic vorticity equation model implemented in Python.
The model uses the spectral transform method to solve the non-divergent
barotropic vorticity equation on the sphere. The tangent linear and adjoint
formulations are also provided.


## Getting started

The code will work without installing the barotropic package, as long as
dependencies are installed (see [Dependencies](#dependencies) for details).
You can also install the barotropic package itself, but you don't need to.
There are many ways to manage and install python packages, I've provided the
following simple recipe to install everything you need into a virtual
environment. If you are already familiar with managing Python dependencies and
installing and using Jupyter and want to go your own way, that should work
too.

```bash
# Clone the repository
git clone https://github.com/ajdawson/python-barotropic-model.git

# Enter the project root directory and create a virtual environment then
# activate it before installing dependencies.
cd python-barotropic-model
python3 -m venv .venv
. .venv/bin/activate

# Install the barotropic package and all required dependencies plus
# Jupyter, matplotlib and netcdf4 so that all notebooks can be used.
#
# Make sure you have the FFTW system package installed first, using
# whatever package manager or installation method you normally use on
# your system, otherwise the installation of shtns will fail.
python3 -m pip install -e . jupyter matplotlib netcdf4

# Optionally run Jupyter Lab and examine the provided notebooks.
# This should open a web browser to Jupyter home page, and you can
# select notebooks from the panel on the left of the screen.
jupyter lab
```

Once installation is complete you can take a look at the example notebooks to
see how the model is used, and then try experimenting yourself. Start with the
[1_idealized_test_case.ipynb](1_idealized_test_case.ipynb) notebook which explains
in detail how a model is configured and run.


## Dependencies

The following packages need to be installed to use the software:

* `numpy`
* `shtns`
* `xarray`

If you are building the `shtns` package from source (e.g., installing with pip)
it requires that [FFTW](https://fftw.org) is installed on your system first.

To run all the notebooks you'll need some additional packages installed:

* `jupyter`
* `matplotlib`
* `netcdf4`


## Model details

Documentation for each model component is in the `docs/` directory:

* [Model description](docs/model_description.md) explains the formulation of the nonlinear model and its numerical solution.
* [Tangent linear model](docs/tangent_linear.md) derives the tangent linear model from the nonlinear model.
* [Adjoint model](docs/adjoint.md) describes how the adjoint model is constructed.
