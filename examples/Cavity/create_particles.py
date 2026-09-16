from pathlib import Path

import h5py
import numpy as np


# Adjustable settings
PARTICLE_SPACING = 1.0e-2
WALL_LAYERS = 3
DOMAIN_BOUNDS = ((0.0, 1.0), (0.0, 1.0))
RHO = 1000.0
NU = 1.0e-3

CASE_DIR = Path(__file__).resolve().parent


def case_name(value):
    mantissa, exponent = f"{value:.12e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def points(x, y):
    grid = np.meshgrid(x, y)
    return np.column_stack((grid[0].ravel(), grid[1].ravel()))


def save_h5(path, xyz, tensors=None):
    with h5py.File(path, "w") as file:
        file.create_group("metadata").attrs.update(
            sim_dim=2,
            particle_spacing=PARTICLE_SPACING,
            num_particles=xyz.shape[0],
        )
        file.create_group("properties").attrs.update(
            rho=RHO,
            nu=NU,
            m=RHO*PARTICLE_SPACING**2,
        )
        group = file.create_group("tensor")
        group.create_dataset("xyz", data=xyz, compression="gzip", compression_opts=4)
        for name, values in (tensors or {}).items():
            group.create_dataset(name, data=values, compression="gzip", compression_opts=4)


def create_fluid():
    spacing = PARTICLE_SPACING
    radius = 0.5*spacing
    (x_min, x_max), (y_min, y_max) = DOMAIN_BOUNDS
    x = np.arange(x_min + radius, x_max, spacing)
    y = np.arange(y_min + radius, y_max, spacing)
    return points(x, y)


def create_boundary():
    spacing = PARTICLE_SPACING
    radius = 0.5*spacing
    (x_min, x_max), (y_min, y_max) = DOMAIN_BOUNDS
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
    vertical_y = np.genfromtxt(
        CASE_DIR/"inverse/cavity_x_velocity_vertical_centerline.csv",
        delimiter=",",
        names=True,
    )["y"]
    horizontal_x = np.genfromtxt(
        CASE_DIR/"inverse/cavity_y_velocity_horizontal_centerline.csv",
        delimiter=",",
        names=True,
    )["x"]
    vertical = np.column_stack((np.full(vertical_y.shape, 0.5), vertical_y))
    horizontal = np.column_stack((horizontal_x, np.full(horizontal_x.shape, 0.5)))
    return np.concatenate((vertical, horizontal))


def main():
    output_dir = CASE_DIR/case_name(PARTICLE_SPACING)
    fluid = create_fluid()
    wall, VM = create_boundary()
    sensor = create_sensors()

    output_dir.mkdir(exist_ok=True)
    save_h5(output_dir/"water.h5", fluid, {"u": np.zeros_like(fluid)})
    save_h5(output_dir/"wall.h5", wall, {"u": np.zeros_like(wall)})
    save_h5(output_dir/"VM.h5", VM["xyz"], {
        "normal_vector": VM["normal_vector"],
        "dist_wall": VM["dist_wall"],
    })
    save_h5(output_dir/"sensor.h5", sensor)
    print(f"Saved Cavity particles to {output_dir}")
    print(f"  fluid: {fluid.shape[0]}")
    print(f"  wall : {wall.shape[0]}")


if __name__ == "__main__":
    main()
