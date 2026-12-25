# Simulation Cases

The `examples` directory contains solvers assembled from the reusable CraftSPH modules, together with their configurations, variable definitions, and particle data. These files do not require a fixed name or directory layout. Their paths are connected through the simulation configuration.

[Back to the project README](../README.md)

## Running a Case

Pass a configuration file to the runner from the repository root. For example:

```bash
python run.py examples/Poiseuille/ISPH.yaml
```

`run.py` loads the configuration, reads the particle data, imports the configured solver module, and repeatedly calls `Solver.step()` until `end_time` is reached.

The paths stored in a configuration are interpreted relative to the current working directory, not relative to the configuration file. Run from the directory assumed by those paths or use paths appropriate for the calling project.

## Case Interface

A simulation case consists of four inputs. Their file names and locations are arbitrary, but their contents follow the interfaces below.

| Input | Purpose |
|---|---|
| Configuration | Selects files, numerical methods, runtime, time stepping, and output |
| Variable definitions | Declares particle field shapes and data types |
| Particle data | Stores particle coordinates, initial fields, and physical properties in HDF5 |
| Solver | Defines initialization and one simulation step |

## Configuration

The configuration is a YAML file loaded by OmegaConf. It records the analysis conditions independently of the time-evolution algorithm so that numerical settings can be changed without rewriting the solver. All top-level keys expected by `SPHSimulationState` must be present, including keys whose value is `null`, and their presence and types are checked during initialization.

| Group | Keys |
|---|---|
| Runtime | `sim_dim`, `device`, `dtype`, `backup` |
| Files | `solver`, `variables`, `save_dir`, `restart` |
| Time | `fixed_time_step`, `dt`, `dt_constraints`, `sound_speed`, `end_time`, `save_interval` |
| Numerics | `kernel`, `operator`, `linear_solver`, `preconditioning` |
| Resolution | `particle_spacing`, `smoothing_length_factor`, `bucket_spacing_factor` |
| Objects | `objects`, `object_sets` |
| Output | `save_objects`, `save_values`, `save_names`, `out_log` |

Important constraints include:

- `sim_dim` must be `2` or `3`.
- `end_time`, `save_interval`, and `particle_spacing` must be positive.
- `smoothing_length_factor` and `bucket_spacing_factor` must be at least `1.0`.
- A fixed time step requires a positive `dt` and an empty `dt_constraints` mapping.
- An adaptive time step requires `dt: null` and at least one positive constraint value.
- The supported time-step constraints are `upper`, `advection`, `acoustic`, `acceleration`, and `viscous_diffusion`.
- The `upper` value is the maximum time-step size; the other values are coefficients in their respective constraints.
- `sound_speed` must be positive when specified and is required by the `acoustic` constraint.
- Every object entry requires an integer `id`, a string `key`, and a particle-data `path`.

Use an existing configuration as the starting point for a new case because the complete configuration also contains the nested restart and time-step settings.

## Variable Definitions

The variable-definition YAML declares the order and data type of each particle field.

```yaml
scalar_field:
  order: 0
  dtype: float

vector_field:
  order: 1
  dtype: float

interior_mask:
  order: 0
  dtype: bool
```

The supported definitions are:

| Definition | Particle tensor shape or type |
|---|---|
| `order: 0` | `(N, 1)` |
| `order: 1` | `(N, sim_dim)` |
| `dtype: float` | Configured PyTorch floating-point type |
| `dtype: bool` | PyTorch Boolean type |

Variable names cannot contain `.` or end with the reserved suffixes `_initial` and `_SPH`. The following internal names are also reserved:

`num`, `xyz`, `_tmp`, `inter`, `splash`, `neighbor`, `_tmp_x2y`, `object_id`, `sub_splash`, `bias_vector`, `free_surface`, `normal_vector`, `bucket_indices`, `sub_free_surface`, and `surface_signed_distance`.

At runtime, a field is accessed by variable name and particle type, such as `particle.vector_field.object_a`. The particle object also stores common analysis state such as the current time, step number, time-step size, kernel radius, and neighbor information.

## Particle Objects and Object Sets

Each entry in `objects` assigns an integer identifier, a name, and an HDF5 file to one particle type.

```yaml
objects:
  - id: 0
    key: object_a
    path: ./XX/object_a.h5
  - id: 1
    key: object_b
    path: ./XX/object_b.h5

object_sets:
  all: [object_a, object_b]
```

For this configuration, `particle.vector_field.object_a` and `particle.vector_field.object_b` access individual particle types, while `particle.vector_field.all` accesses the combined tensor. Assigning a tensor to an object set automatically partitions it according to the number of particles in each constituent type.

Object sets are also used to express relations between arbitrary source and target particle groups. Neighbor information is stored with a `source2target` name such as `object_a2all`.

## Particle Data

Each configured object is stored in an HDF5 file with three required groups.

```text
/
├── metadata
├── properties
└── tensor
```

The required and optional contents are:

| Location | Content |
|---|---|
| `metadata.attrs["sim_dim"]` | Spatial dimension matching the configuration |
| `metadata.attrs["particle_spacing"]` | Particle spacing matching the configuration |
| `properties.attrs[...]` | Scalar physical properties shared by the object's particles |
| `tensor/xyz` | Required coordinates with shape `(N, sim_dim)` |
| `tensor/<field>` | Optional initial value of a declared variable |

Every tensor field must be a built-in or declared variable and must match the shape implied by its variable definition. Each physical-property name must also appear in the variable-definition YAML. Physical properties are expanded to `(N, 1)` tensors and are also preserved as `<name>_initial` and `<name>_SPH` particle variables.

## Solver Interface

The Python module referenced by `solver` must expose a class named `Solver`.

```python
class Solver:
    def __init__(self, particle):
        self.particle = particle

    def step(self):
        self.particle.start_step()

        # update neighbors and advance the physical fields

        self.particle.end_step()
```

`run.py` constructs the solver as `Solver(particle)` and calls `step()` without arguments. A typical step updates neighbor information, constructs the required modules, evaluates equation or correction terms, integrates the particle fields, and writes the configured output. The solver owns the governing equations, numerical treatments, and integration order.

For a forward simulation, each step normally calls `particle.start_step()` once before the calculation and `particle.end_step()` once afterward. These methods update time and bucket information, write configured output, and check the particle state.

A solver may use `torch.no_grad()` when gradients are unnecessary. For inverse analysis, differentiable quantities can be defined as `torch.nn.Parameter` and evaluated inside `torch.enable_grad()`. Only operations that contribute to the required gradient need to remain in the computational graph. Discrete procedures such as neighbor search, particle addition or deletion, and particle classification may be excluded.

The Taylor–Green inverse examples use a separate epoch-based runner that calls `Solver.step(epoch=epoch)`.

```bash
python examples/TaylorGreen/inverse/run.py examples/TaylorGreen/inverse/ISPH.yaml
```
