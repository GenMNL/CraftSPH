from pathlib import Path

import h5py
import numpy as np


# Adjustable settings
PARTICLE_SPACING = 2.0e-2
WALL_LAYERS = 3
FLUID_BOUNDS = ((0.0, 1.01), (0.0, 1.0))
WALL_BOUNDS = ((0.0, 1.0), (0.0, 1.0))
RHO = 1.0
NU = 1.0e-2


def case_name(value):
    mantissa, exponent = f"{value:.12e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def points(x, y):
    grid = np.meshgrid(x, y)
    return np.column_stack((grid[0].ravel(), grid[1].ravel()))


def velocity(xyz):
    x, y = xyz[:, 0], xyz[:, 1]
    return np.column_stack((
        np.sin(np.pi*x)*np.cos(np.pi*y),
        -np.cos(np.pi*x)*np.sin(np.pi*y),
    ))


def save_h5(path, xyz, mass, tensors=None, sensor=False):
    with h5py.File(path, "w") as file:
        metadata = file.create_group("metadata")
        metadata.attrs.update(
            sim_dim=2,
            particle_spacing=PARTICLE_SPACING,
            num_particles=xyz.shape[0],
        )
        if sensor:
            metadata.attrs["num_points"] = xyz.shape[0]
        file.create_group("properties").attrs.update(
            rho=RHO,
            nu=NU,
            m=mass,
        )
        group = file.create_group("tensor")
        group.create_dataset("xyz", data=xyz, compression="gzip", compression_opts=4)
        for name, values in (tensors or {}).items():
            group.create_dataset(name, data=values, compression="gzip", compression_opts=4)


def create_fluid():
    radius = 0.5*PARTICLE_SPACING
    (x_min, x_max), (y_min, y_max) = FLUID_BOUNDS
    x = np.arange(x_min + radius, x_max - radius, PARTICLE_SPACING)
    y = np.arange(y_min + radius, y_max + radius, PARTICLE_SPACING)
    xyz = points(x, y)
    mass = (x_max - x_min)*(y_max - y_min)/xyz.shape[0]*RHO
    return xyz, mass


def create_boundary():
    spacing = PARTICLE_SPACING
    radius = 0.5*spacing
    (x_min, x_max), (y_min, y_max) = WALL_BOUNDS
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

    wall = np.concatenate(walls)
    VM = np.concatenate(VMs)
    offset = wall - VM
    distance = np.linalg.norm(offset, axis=1, keepdims=True)
    return wall, {
        "xyz": VM,
        "normal_vector": offset/(distance + 1.0e-30),
        "dist_wall": distance,
    }


def create_sensors():
    coordinates = np.linspace(0.25, 0.75, 3)
    return points(coordinates, coordinates)


def main():
    output_dir = Path(__file__).resolve().parent/case_name(PARTICLE_SPACING)
    fluid, mass = create_fluid()
    wall, VM = create_boundary()

    output_dir.mkdir(exist_ok=True)
    save_h5(output_dir/"fluid.h5", fluid, mass, {"u": velocity(fluid)})
    save_h5(output_dir/"wall.h5", wall, mass, {"u": velocity(wall)})
    save_h5(output_dir/"VM.h5", VM["xyz"], mass, {
        "normal_vector": VM["normal_vector"],
        "dist_wall": VM["dist_wall"],
    })
    save_h5(output_dir/"sensor.h5", create_sensors(), 0.0, sensor=True)
    print(f"Saved TaylorGreen particles to {output_dir}")
    print(f"  fluid: {fluid.shape[0]}")
    print(f"  wall : {wall.shape[0]}")


if __name__ == "__main__":
    main()
