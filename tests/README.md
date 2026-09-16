# Test Suite

The test suite verifies the reusable numerical components independently of the simulation configurations and HDF5 datasets under `examples`.

[Back to the project README](../README.md)

## Running the Tests

Install pytest in the active environment and run the suite from the repository root.

```bash
python -m pip install pytest
python -m pytest -q
```

CUDA cases are skipped automatically when CUDA is unavailable. CPU cases remain active for both `float32` and `float64`.

## Test Coverage

The suite covers:

- config-free particle state construction from PyTorch tensors
- bucket construction and source-to-target neighbor search
- identical, overlapping, containing, reordered, and disjoint object sets
- kernel symmetry, compact support, normalization, and spatial derivatives
- spatial convergence of gradient and Laplacian operators
- agreement between matrix and non-matrix operator forms
- iterative linear solves with dense and sparse matrices
- direct and linear-system boundary conditions
- automatic differentiation through kernels, operators, boundaries, and linear solvers
- CPU and CUDA execution with `float32` and `float64`
- supported time-integration formulas

Simulation configurations, particle files, and case-specific solvers are intentionally checked by running the corresponding case rather than by the shared unit suite.

## Test Organization

| File | Responsibility |
|---|---|
| `cases.py` | Registers implementations for the shared tests |
| `conftest.py` | Provides particle, kernel, boundary, matrix, runtime, and field fixtures |
| `test_particle_state.py` | Config-free state construction and module integration |
| `test_neighbor_search.py` | Neighbor and bucket behavior |
| `test_kernels.py` | Kernel values and derivatives |
| `test_operators.py` | Operator equivalence and convergence |
| `test_linear_solvers.py` | Linear-system solutions |
| `test_boundary_conditions.py` | Boundary formulas and corrections |
| `test_autograd.py` | Automatic-differentiation behavior |
| `test_runtime_compatibility.py` | Device and floating-point compatibility |
| `test_public_interface.py` | Configuration-name dispatch |
| `test_time_integration.py` | Time-integration formulas and convergence |

## Adding an Implementation

Register a new reusable implementation in `cases.py` to include it in the common tests.

```python
KERNELS = {
    # existing entries
    "new_kernel": (NewKernel, support_radius_factor),
}

OPERATORS = {
    # existing entries
    "new_operator": NewOperator,
}

LINEAR_SOLVERS = {
    # existing entries
    "NewSolver": (NewSolver, "symmetric"),
}
```

The registries have the following meanings:

- A kernel entry maps its public configuration name to its class and support radius divided by `h`.
- An operator entry maps its public configuration name to its class.
- A linear-solver entry maps its public configuration name to its class and either `"symmetric"` or `"nonsymmetric"`.

Device, floating-point type, spatial dimension, and field-component combinations are supplied by fixtures. They do not need to be repeated when registering an implementation. Add a focused test only for behavior unique to the new implementation.

## Expected Skips and Xfails

CUDA runtime cases are expected to skip on a machine without CUDA. The CG early-convergence adjoint test is marked as a strict expected failure because an accidentally exact Krylov solve changes the executed iteration count discontinuously.
