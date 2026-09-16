from pathlib import Path

import h5py
import numpy as np


# Adjustable settings
PARTICLE_SPACING = 1.25e-3
WALL_LAYERS = 2
TANK_BOUNDS = ((0.0, 1.61), (0.0, 1.61))
WATER_BOUNDS = ((0.0, 0.6), (0.0, 0.6))
RHO = 1000.0
NU = 1.0e-6

# Fixed experimental sensor locations
SENSORS = np.array([
    [1.61, 0.003],
    [1.61, 0.015],
    [1.61, 0.030],
    [1.61, 0.080],
])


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


def create_water():
    radius = 0.5*PARTICLE_SPACING
    (x_min, x_max), (y_min, y_max) = WATER_BOUNDS
    x = np.arange(x_min + radius, x_max, PARTICLE_SPACING)
    y = np.arange(y_min + radius, y_max, PARTICLE_SPACING)
    return points(x, y)


def create_boundary():
    spacing = PARTICLE_SPACING
    radius = 0.5*spacing
    (x_min, x_max), (y_min, y_max) = TANK_BOUNDS
    x = np.arange(x_min, x_max, spacing) + radius
    y = np.arange(y_min, y_max, spacing) + radius
    left = x_min - (np.arange(WALL_LAYERS) + 0.5)*spacing
    right = x_max + (np.arange(WALL_LAYERS) + 0.5)*spacing
    lower = y_min - (np.arange(WALL_LAYERS) + 0.5)*spacing

    bottom = points(np.concatenate((left[::-1], x, right)), lower)
    left_wall = np.concatenate([points([layer], y) for layer in left])
    right_wall = np.concatenate([points([layer], y) for layer in right])
    walls = [bottom, left_wall, right_wall]

    bottom_VM = np.clip(bottom, (x_min, y_min), (x_max, y_max))
    bottom_VM[:, 1] = y_min
    left_VM = left_wall.copy()
    left_VM[:, 0] = x_min
    right_VM = right_wall.copy()
    right_VM[:, 0] = x_max
    VMs = [bottom_VM, left_VM, right_VM]

    wall = np.concatenate(walls)
    VM = np.concatenate(VMs)
    offset = wall - VM
    distance = np.linalg.norm(offset, axis=1, keepdims=True)
    return wall, {
        "xyz": VM,
        "normal_vector": offset/(distance + 1.0e-30),
        "dist_wall": distance,
    }


def main():
    output_dir = Path(__file__).resolve().parent/case_name(PARTICLE_SPACING)
    water = create_water()
    wall, VM = create_boundary()

    output_dir.mkdir(exist_ok=True)
    save_h5(output_dir/"water.h5", water, {"u": np.zeros_like(water)})
    save_h5(output_dir/"wall.h5", wall, {"u": np.zeros_like(wall)})
    save_h5(output_dir/"VM.h5", VM["xyz"], {
        "normal_vector": VM["normal_vector"],
        "dist_wall": VM["dist_wall"],
    })
    save_h5(output_dir/"sensor.h5", SENSORS)
    print(f"Saved DamBreak particles to {output_dir}")
    print(f"  water: {water.shape[0]}")
    print(f"  wall : {wall.shape[0]}")


if __name__ == "__main__":
    main()
