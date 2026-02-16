# A barotropic vorticity equation model

This is a simple barotropic vorticity equation model implemented in Python.
The model uses the spectral transform method to solve the non-divergent
barotropic vorticity equation on the sphere.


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
[idealized_test_case.ipynb](idealized_test_case.ipynb) notebook which explains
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

The model uses the same numerical scheme as the GFDL barotropic model. The
following is a short summary of how the model works, but if you want to read
up on the full details I recommend reading the GFDL idealized models
documentation which can be found here: https://www.gfdl.noaa.gov/idealized-spectral-models-quickstart/.

The model solves the barotropic vorticity equation which is expressed as:

$$\frac{D \omega}{D t} = 0,$$

where $\omega$ is the absolute vorticity. In spherical coordinates with $\theta$ for latitude and $\lambda$ for longitude this becomes

$$\frac{\partial \zeta}{\partial t} = - J\left( \psi, f + \zeta \right),$$

where $f = 2 \Omega \sin \theta$ is vorticity due to rotation (Coriolis), $\zeta$ is the radial component of relative vorticity, the streamfunction $\psi$ is defined as the solution of Poisson's equation on the surface of the sphere $\nabla^2 \psi = \zeta$, and the Jacobian, $J$, is defined as

$$J\left( A, B \right) = \frac{1}{a^2 \cos \theta}\left( \frac{\partial A}{\partial \lambda} \frac{\partial B}{\partial \theta} - \frac{\partial B}{\partial \lambda} \frac{\partial A}{\partial \theta} \right).$$

The transform algorithm used to compute the numerical solution is as follows:

1. Calculate $\left( f + \zeta \right)$ on the model grid at time $t$.
2. Calculate $\left( f + \zeta \right)v$ and $-\left( f + \zeta \right)u$ on the grid.
3. Calculate the vorticity tendency as the curl of the vector $\left( \left(f + \zeta \right) v , -\left( f + \zeta \right) u \right)$, calculated in spectral space.
4. Apply damping in spectral space.
5. Use a leapfrog time step to calculate the spectral vorticity at time $t + \Delta t$, and apply time filtering to spectral vorticity at time $t$.
6. Calculate $\zeta$ and $u$ and $v$ wind components on the model grid at time $t + \Delta t$, from the spectral vorticity at time $t + \Delta t$.
