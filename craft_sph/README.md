# Core Library

The `craft_sph` package contains the problem-independent numerical components of CraftSPH. It is designed around composable components rather than as a monolithic solver: a case-specific `Solver` selects and combines the components, governing equations, stabilization, and time-integration procedure required for an analysis.

[Back to the project README](../README.md)

## Architecture

| Component | Main interface | Purpose |
|---|---|---|
| Particle state | `ParticleState` | Builds particle fields directly from PyTorch tensors |
| Simulation state | `SPHSimulationState` | Loads configuration and particle data, manages time and output |
| Neighbor search | `NeighborSearch` | Builds bucket indices and source-to-target neighbor relations |
| Kernels | `KernelFunction` | Selects kernels and performs SPH interpolation |
| Operators | `FunctionsAndOperators` | Provides spatial operators, linear solvers, and stabilization methods |
| Boundary conditions | `BoundaryConditions` | Applies velocity, Neumann, free-surface, inlet, outlet, and penetration treatments |
| Linear boundary conditions | `BoundaryConditionsLinearEquation` | Applies Dirichlet and Neumann conditions to linear systems |
| Time integration | `TimeIntegration` | Provides explicit time-integration formulas |
| Output | `save_vtk` | Writes selected particle types and variables for post-processing |

The modules do not hard-code problem-specific particle types or variable names. They receive a particle state and neighbor information, allowing the same implementation to be reused by different physical models and by config-free PyTorch code.

## Particle and Object Management

`ParticleState` provides the tensor state required by the numerical modules without configuration or file I/O. Coordinates may be supplied as one tensor or as a mapping of particle-object names to tensors. The spatial dimension, dtype, device, and particle counts are inferred from the coordinates.

```python
from craft_sph import ParticleState
from craft_sph.functions_and_operators import FunctionsAndOperators
from craft_sph.neighbor_search import NeighborSearch

particle = ParticleState(
    xyz,
    h=0.1,
    kernel="quintic",
    operator="classical_sph",
    fields={"density": density, "mass": mass, "field": field},
)
NeighborSearch.update_bucket(particle)
NeighborSearch.update_neighbor(particle, source="source", target="source")

function = FunctionsAndOperators(particle, "source2source", "density", "mass")
laplacian = function.laplacian("field")
```

The supplied tensors are retained without copying, detaching, or changing their dtype or device. This preserves their connection to the PyTorch autograd graph. `particle_spacing` may be supplied when using boundary or particle-shifting operations that require it.

The smoothing length, kernel, and operator are specified explicitly when constructing `ParticleState`; no numerical method is selected implicitly.

`SPHSimulationState` extends the same state interface with YAML and HDF5 initialization, time-step management, restart, logging, and output for complete simulations. Existing solvers and `run.py` continue to use this config-based interface.

A registered field is accessed by its variable and particle-object names, for example `particle.field.object_a`.

Several particle types can be grouped into an object set. If `all` contains `object_a` and `object_b`, `particle.field.all` returns their values as one tensor. Assignment to an object set is partitioned back into its constituent particle types. Material properties loaded from particle data are also exposed using consistent names for the current, initial, and SPH-interpolated values.

This organization allows new physical quantities, auxiliary features, and neural-network outputs to be added without changing the interfaces of the numerical modules.

## Kernels

The kernel is selected with the `kernel` value in `ParticleState` or the simulation configuration.

| Value | Implementation | Support radius |
|---|---|---:|
| `cubic` | Cubic spline | `2h` |
| `quintic` | Quintic spline | `3h` |
| `gaussian` | Truncated Gaussian | `3h` |
| `wendland`, `wendland_c2` | Wendland C2 | `2h` |
| `wendland_c4` | Wendland C4 | `2h` |
| `spiky` | Spiky | `h` |
| `poly6` | Poly6 | `h` |

`KernelFunction` supplies kernel weights, derivatives, particle volumes, and normalized or unnormalized SPH interpolation.

## Operators

The spatial formulation is selected with the `operator` value in `ParticleState` or the simulation configuration. Standard and high-accuracy formulations share the same interface, while formulation-specific corrections remain encapsulated inside each implementation. A solver can therefore change the approximation model without rewriting the governing procedure.

The common interface provides gradient, Jacobian, divergence, rotation, and Laplacian operations, with higher-order derivatives available where supported. Matrix representations are also available when a user-defined scheme requires a linear system.

`FunctionsAndOperators` is normally constructed from a particle state and an existing neighbor relation.

```python
from craft_sph.functions_and_operators import FunctionsAndOperators

function = FunctionsAndOperators(
    particle,
    x2y="source2target",
    density="density",
    mass="mass",
)

jacobian = function.jacobian("field")
laplacian = function.laplacian("field")
```

Scalar gradients require a field with one component. Rotation requires a spatial vector field whose component count equals `sim_dim`. Jacobian and Laplacian operations also accept fields with other component counts.

## Neighbor Search

Neighbor search is performed in two stages.

```python
from craft_sph.neighbor_search import NeighborSearch

NeighborSearch.update_bucket(particle)
NeighborSearch.update_neighbor(particle, source="source", target="target")
```

The resulting relation is stored as `particle.neighbor.source2target`. Composite object sets may be used as either the source or target. Existing relations can also be reduced with `extract_neighbor_subset` or filtered with `exclude_target_from_neighbor`.

Each neighbor relation stores target indices, relative position vectors, relative distances, and masks. Keeping neighbor generation separate from kernels and differential operators allows the same relation to be reused by multiple numerical operations.

## Boundary Conditions

Wall boundaries are represented using wall particles and virtual markers. `BoundaryConditions` provides:

- slip, non-slip, and hybrid velocity conditions
- Neumann values on virtual markers
- free-surface detection
- prevention of boundary penetration
- inlet and outlet particle transfer

Inlet and outlet operations consistently transfer all registered fields when particles are added, moved, or removed. Free-surface detection classifies particles for pressure conditions, force masking, and particle-shifting restrictions.

`BoundaryConditionsLinearEquation` applies source or boundary Dirichlet conditions and boundary Neumann conditions to sparse linear systems.

## Linear Solvers

The iterative solver is selected with the `linear_solver` value in `ParticleState` or the simulation configuration.

| Configuration value | Matrix type |
|---|---|
| `CG` | Symmetric |
| `BiCGSTAB` | Nonsymmetric |
| `BiCGSAFE` | Nonsymmetric |

Set `linear_solver` to `null` when no linear solve is required. When a user-defined scheme contains a linear system, it can be solved through `FunctionsAndOperators.solve_linear_equation` without fixing the physical meaning of that system in the library.

## Stabilization and Particle Shifting

`FunctionsAndOperators` exposes optional field-correction, stabilization, collision, and particle-shifting modules through the same particle and neighbor interfaces used by the differential operators.

These methods update only the tensors selected by the case solver. The order in which they are applied remains part of the solver definition.

## Time Integration

`TimeIntegration` provides Euler, Heun RK2, midpoint RK2, RK4, and second-order Adams–Bashforth formulas. A case solver is responsible for selecting the method and supplying each stage value.

The class updates states according to each integration formula but does not automate an entire time step. A multistage solver remains responsible for updating positions, rebuilding neighbors, and recomputing operators at the appropriate stages.

## Data Output

Simulation results are written in VTK format for post-processing with applications such as ParaView. Particle types, variables, output names, and output intervals are selected through the configuration. Log data and optional restart backups are also supported.

## Automatic Differentiation

The numerical components use PyTorch tensor operations and can participate in automatic differentiation. Kernels, spatial operators, boundary operations, and iterative linear solvers are covered by gradient tests. Differentiable parameters can be registered as `torch.nn.Parameter` and evaluated using the standard PyTorch autograd workflow.

Automatic differentiation through a complete simulation depends on the case solver. A solver intended for optimization must preserve the computational graph and must not wrap the differentiated operations in `torch.no_grad()`.

The differentiated range is deliberately controlled by the solver. Neighbor search, particle addition or deletion, and particle classification change connectivity or discrete states and may therefore be excluded from the graph. Iterative implicit solves may also be excluded when their differentiation is unnecessary or too costly. This makes it possible to balance differentiability, numerical behavior, and computational cost for each application.

## Adding an Implementation

Place a reusable implementation in the corresponding package:

- kernels in `craft_sph/kernels/`
- operators in `craft_sph/operators/`
- iterative solvers in `craft_sph/linear_solver/`
- boundary algorithms in `craft_sph/boundary/`
- stabilization in `craft_sph/stabilization/` or `craft_sph/particle_shifting/`

Add its public configuration name to `KernelFunction` or `FunctionsAndOperators`, then register kernels, operators, or linear solvers in [`tests/cases.py`](../tests/cases.py) so the shared tests include the new implementation.
