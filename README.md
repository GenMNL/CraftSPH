# CraftSPH

[![Version](https://img.shields.io/badge/version-0.2.0-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

CraftSPH is a high-accuracy, composable, and differentiable Smoothed Particle Hydrodynamics (SPH) framework implemented in PyTorch. Rather than prescribing fixed governing equations or a fixed time-integration scheme, it provides independent numerical modules that users combine into a solver for conventional simulation, inverse analysis, or integration with deep learning models.

## Features

- Composable solver construction from reusable, problem-independent components
- Common interfaces for standard and high-accuracy numerical formulations
- Intuitive construction of explicit and implicit schemes from the same modules
- Unified management of particle types, physical variables, and material properties
- Selective automatic differentiation for inverse analysis and hybrid SPH–deep learning models
- Two- and three-dimensional execution on CPUs and CUDA GPUs with `float32` or `float64`
- Reproducible simulation settings through YAML configuration and HDF5 particle input

## Installation

Clone this repository or add it to another project as a Git submodule.

```bash
git clone https://github.com/GenMNL/CraftSPH.git
cd CraftSPH
```

Install a PyTorch build appropriate for the required CPU or CUDA environment by following the [PyTorch installation guide](https://pytorch.org/get-started/locally/). PyTorch is intentionally excluded from the project dependencies because its installation depends on the target compute environment. Then install CraftSPH in editable mode.

```bash
python -m pip install -e .
```

An editable installation makes `craft_sph` importable from any working directory while keeping it linked to this source tree. Changes to the Python source therefore take effect without reinstalling the package. The same installation can be performed from a parent project with `python -m pip install -e path/to/CraftSPH`.

Exact versions of the remaining dependencies are not pinned. CraftSPH is currently tested with Python 3.12 and PyTorch 2.7.

## Quick Start

A simulation is started by passing a configuration file under `examples/` to `run.py`. For example:

```bash
python run.py examples/Poiseuille/ISPH.yaml
```

For example, run the 2D DamBreak case with either solver:

```bash
python run.py examples/DamBreak/ISPH.yaml
python run.py examples/DamBreak/WCSPH.yaml
```

Set `resolution` at the top of the selected configuration to choose the particle spacing. The ISPH configuration supports four spacings; the WCSPH validation uses `1.25e-3`.

Run the command from a directory that matches the relative paths in the configuration. Before running, set `device` and `save_dir` for the local environment.

When CraftSPH is included as a submodule, run it from the CraftSPH directory so that the relative paths in the configuration resolve correctly.

```bash
cd path/to/CraftSPH
python run.py examples/Poiseuille/ISPH.yaml
```

## Documentation

- [Core library](craft_sph/README.md) — numerical components and extension points
- [Simulation cases](examples/README.md) — configuration, particle data, variables, and solver interface
- [Test suite](tests/README.md) — verification coverage and registration of new implementations

## License

CraftSPH is released under the [MIT License](LICENSE).
