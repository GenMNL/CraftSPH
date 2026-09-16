from pathlib import Path

import h5py
import numpy as np


# Adjustable settings
PARTICLE_SPACING = 0.02
WALL_LAYERS = 3
FLUID_BOUNDS = ((0.0, 2.001), (0.0, 1.3))
TANK_BOUNDS = ((0.0, 2.0), (0.0, 1.3))
MEAN_SURFACE_HEIGHT = 1.0
WAVE_AMPLITUDE = 0.1
RHO = 1000
NU = 1.0e-6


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


def create_fluid():
    radius = 0.5*PARTICLE_SPACING
    (x_min, x_max), (y_min, y_max) = FLUID_BOUNDS
    x = np.arange(x_min + radius, x_max - radius, PARTICLE_SPACING)
    y = np.arange(y_min + radius, y_max + radius, PARTICLE_SPACING)
    all_xyz = points(x, y)

    surface = MEAN_SURFACE_HEIGHT + WAVE_AMPLITUDE*np.cos(np.pi*all_xyz[:, 0])
    fluid_xyz = all_xyz[all_xyz[:, 1] < surface]
    volume = (x_max - x_min)*(y_max - y_min)*(fluid_xyz.shape[0]/all_xyz.shape[0])
    return fluid_xyz, volume/fluid_xyz.shape[0]*RHO


def create_boundary():
    spacing = PARTICLE_SPACING
    radius = 0.5*spacing
    (x_min, x_max), (y_min, y_max) = TANK_BOUNDS

    x = np.arange(x_min, x_max, spacing) + radius
    y = np.arange(y_min, y_max, spacing) + radius
    left = x_min - (np.arange(WALL_LAYERS) + 0.5)*spacing
    right = x_max + (np.arange(WALL_LAYERS) + 0.5)*spacing
    lower = y_min - (np.arange(WALL_LAYERS) + 0.5)*spacing
    upper = y_max + (np.arange(WALL_LAYERS) + 0.5)*spacing

    walls = [points(left, y), points(right, y), points(x, lower), points(x, upper)]
    VMs = [wall.copy() for wall in walls]
    for VM, axis, value in zip(VMs, (0, 0, 1, 1), (x_min, x_max, y_min, y_max)):
        VM[:, axis] = value

    for x_wall, x_vm in ((left, x_min), (right, x_max)):
        for y_wall, y_vm in ((lower, y_min), (upper, y_max)):
            wall = points(x_wall, y_wall)
            walls.append(wall)
            VMs.append(np.repeat([[x_vm, y_vm]], wall.shape[0], axis=0))

    wall_xyz = np.concatenate(walls)
    VM_xyz = np.concatenate(VMs)
    offset = wall_xyz - VM_xyz
    distance = np.linalg.norm(offset, axis=1, keepdims=True)
    return {
        "wall": {"xyz": wall_xyz},
        "VM": {
            "xyz": VM_xyz,
            "normal_vector": offset/(distance + 1.0e-30),
            "dist_wall": distance,
        },
    }


def main():
    output_dir = Path(__file__).resolve().parent/case_name(PARTICLE_SPACING)
    metadata = {"sim_dim": 2, "particle_spacing": PARTICLE_SPACING}

    fluid_xyz, mass = create_fluid()
    boundary = create_boundary()
    properties = {"nu": NU, "rho": RHO, "m": mass}

    output_dir.mkdir(exist_ok=True)
    save_h5(output_dir/"fluid.h5", metadata, properties, {"xyz": fluid_xyz})
    save_h5(output_dir/"wall.h5", metadata, properties, boundary["wall"])
    save_h5(output_dir/"VM.h5", metadata, properties, boundary["VM"])

    print(f"Saved StandingWave particles to {output_dir}")
    print(f"  fluid: {fluid_xyz.shape[0]}")
    print(f"  wall : {boundary['wall']['xyz'].shape[0]}")


if __name__ == "__main__":
    main()
