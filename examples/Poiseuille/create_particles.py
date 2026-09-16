from pathlib import Path

import h5py
import numpy as np


# Adjustable settings
PARTICLE_SPACING = 0.01
WALL_LAYERS = 3
CHANNEL_BOUNDS = ((0.0, 1.0), (0.0, 0.2))
RHO = 1000.0
NU = 1.0e-6
MAX_VELOCITY = 1.0


def case_name(value):
    mantissa, exponent = f"{value:.12e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def points(x, y):
    grid = np.meshgrid(x, y)
    return np.column_stack((grid[0].ravel(), grid[1].ravel()))


def save_h5(path, metadata, properties, tensors):
    with h5py.File(path, "w") as file:
        for name, attributes in (("metadata", metadata), ("properties", properties)):
            group = file.create_group(name)
            for key, value in attributes.items():
                group.attrs[key] = value
        group = file.create_group("tensor")
        for key, value in tensors.items():
            group.create_dataset(key, data=value, compression="gzip", compression_opts=4)


def velocity(xyz):
    y_min, y_max = CHANNEL_BOUNDS[1]
    height = y_max - y_min
    ux = 4.0*MAX_VELOCITY*(xyz[:, 1] - y_min)*(y_max - xyz[:, 1])/height**2
    return np.column_stack((ux, np.zeros_like(ux)))


def create_fluid():
    radius = 0.5*PARTICLE_SPACING
    (x_min, x_max), (y_min, y_max) = CHANNEL_BOUNDS
    x = np.arange(x_min + radius, x_max, PARTICLE_SPACING)
    y = np.arange(y_min + radius, y_max, PARTICLE_SPACING)
    return points(x, y)


def create_open_boundaries():
    radius = 0.5*PARTICLE_SPACING
    depth = 3*PARTICLE_SPACING
    (x_min, x_max), (y_min, y_max) = CHANNEL_BOUNDS
    y = np.arange(y_min + radius, y_max, PARTICLE_SPACING)
    return {
        "inlet": points(np.arange(x_min - depth + radius, x_min, PARTICLE_SPACING), y),
        "outlet": points(np.arange(x_max + radius, x_max + depth, PARTICLE_SPACING), y),
    }


def create_wall_and_vm():
    spacing = PARTICLE_SPACING
    radius = 0.5*spacing
    depth = 3*spacing
    (x_min, x_max), (y_min, y_max) = CHANNEL_BOUNDS

    x = np.arange(x_min - depth + radius, x_max + depth, spacing)
    lower_y = y_min - (np.arange(WALL_LAYERS) + 0.5)*spacing
    upper_y = y_max + (np.arange(WALL_LAYERS) + 0.5)*spacing
    lower = points(x, lower_y)
    upper = points(x, upper_y)
    wall_xyz = np.concatenate((lower, upper))

    VM_xyz = wall_xyz.copy()
    VM_xyz[:, 0] = np.clip(VM_xyz[:, 0], x_min, x_max)
    VM_xyz[:lower.shape[0], 1] = y_min
    VM_xyz[lower.shape[0]:, 1] = y_max

    normal = np.concatenate((
        np.tile([[0.0, -1.0]], (lower.shape[0], 1)),
        np.tile([[0.0, 1.0]], (upper.shape[0], 1)),
    ))
    distance = np.concatenate((y_min - lower[:, 1:2], upper[:, 1:2] - y_max))
    return {
        "wall": {"xyz": wall_xyz, "u": np.zeros_like(wall_xyz)},
        "VM": {"xyz": VM_xyz, "normal_vector": normal, "dist_wall": distance},
    }


def main():
    output_dir = Path(__file__).resolve().parent/case_name(PARTICLE_SPACING)
    metadata = {"sim_dim": 2, "particle_spacing": PARTICLE_SPACING}
    properties = {"m": RHO*PARTICLE_SPACING**2, "nu": NU, "rho": RHO}

    fluid_xyz = create_fluid()
    open_boundary = create_open_boundaries()
    boundary = create_wall_and_vm()
    tensors = {
        "fluid": {"xyz": fluid_xyz, "u": velocity(fluid_xyz)},
        "inlet": {"xyz": open_boundary["inlet"], "u": velocity(open_boundary["inlet"])},
        "outlet": {"xyz": open_boundary["outlet"], "u": velocity(open_boundary["outlet"])},
        **boundary,
    }

    output_dir.mkdir(exist_ok=True)
    for name, values in tensors.items():
        save_h5(output_dir/f"{name}.h5", metadata, properties, values)

    print(f"Saved Poiseuille particles to {output_dir}")
    for name, values in tensors.items():
        print(f"  {name:<6}: {values['xyz'].shape[0]}")


if __name__ == "__main__":
    main()
