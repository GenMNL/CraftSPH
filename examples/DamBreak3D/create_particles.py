from pathlib import Path

import h5py
import numpy as np


# Adjustable settings
PARTICLE_SPACINGS = (2.5e-2, 2.0e-2)
WALL_LAYERS = 2
TANK_BOUNDS = ((0.0, 3.22), (0.0, 1.0), (0.0, 1.0))
WATER_BOUNDS = ((3.22 - 1.228, 3.22), (0.0, 1.0), (0.0, 0.55))
BOX_BOUNDS = ((0.664, 0.664 + 0.16), (0.3, 0.7), (0.0, 0.16))
RHO = 1000.0
NU = 1.0e-6


# Fixed experimental sensor locations
SENSORS = np.array([
    [0.830, 0.474, 0.025],
    [0.830, 0.474, 0.063],
    [0.830, 0.474, 0.099],
    [0.830, 0.474, 0.136],
    [0.806, 0.526, 0.160],
    [0.769, 0.526, 0.160],
    [0.733, 0.526, 0.160],
    [0.696, 0.526, 0.160],
])


def case_name(value):
    mantissa, exponent = f"{value:.12e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def grid_points(bounds, spacing):
    axes = [np.arange(lower + 0.5*spacing, upper, spacing) for lower, upper in bounds]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def wall_axis(lower, upper, spacing, lower_layers, upper_layers):
    below = lower - spacing*(np.arange(lower_layers, 0, -1) - 0.5)
    inside = np.arange(lower + 0.5*spacing, upper, spacing)
    above = upper + spacing*(np.arange(upper_layers) + 0.5)
    return np.concatenate((below, inside, above))


def save_h5(path, xyz, spacing, tensors=None, with_properties=True):
    with h5py.File(path, "w") as file:
        metadata = file.create_group("metadata")
        properties = file.create_group("properties")
        tensor = file.create_group("tensor")
        metadata.attrs.update({
            "sim_dim": 3,
            "num_particles": xyz.shape[0],
            "particle_spacing": spacing,
        })
        if with_properties:
            properties.attrs.update({"rho": RHO, "nu": NU, "m": RHO*spacing**3})
        tensor.create_dataset("xyz", data=xyz.astype(np.float64))
        for key, value in (tensors or {}).items():
            tensor.create_dataset(key, data=value.astype(np.float64))


def create_tank_boundary(spacing):
    bounds = np.asarray(TANK_BOUNDS)
    lower, upper = bounds[:, 0], bounds[:, 1]
    axes = [
        wall_axis(lower[0], upper[0], spacing, WALL_LAYERS, WALL_LAYERS),
        wall_axis(lower[1], upper[1], spacing, WALL_LAYERS, WALL_LAYERS),
        wall_axis(lower[2], upper[2], spacing, WALL_LAYERS, 0),
    ]
    wall = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    wall = wall[~np.all((lower <= wall) & (wall <= upper), axis=1)]
    VM = np.clip(wall, lower, upper)

    box = np.asarray(BOX_BOUNDS)
    floor_under_box = (VM[:, 2] == lower[2]) & np.all(
        (box[:2, 0] <= VM[:, :2]) & (VM[:, :2] <= box[:2, 1]), axis=1
    )
    wall, VM = wall[~floor_under_box], VM[~floor_under_box]
    distance = np.linalg.norm(wall - VM, axis=1, keepdims=True)
    valid = distance[:, 0] > 0.0
    wall, VM, distance = wall[valid], VM[valid], distance[valid]
    return wall, VM, (wall - VM)/distance, distance


def create_box_boundary(spacing):
    bounds = np.asarray(BOX_BOUNDS)
    lower, upper = bounds[:, 0].copy(), bounds[:, 1]
    lower[2] -= WALL_LAYERS*spacing
    wall = grid_points(np.column_stack((lower, upper)), spacing)

    VM_candidates = []
    for axis, value in ((0, bounds[0, 0]), (0, bounds[0, 1]),
                        (1, bounds[1, 0]), (1, bounds[1, 1]), (2, bounds[2, 1])):
        candidate = np.clip(wall, bounds[:, 0], bounds[:, 1])
        candidate[:, axis] = value
        VM_candidates.append(candidate)
    VM_candidates = np.stack(VM_candidates, axis=1)
    nearest_face = np.argmin(np.linalg.norm(wall[:, None] - VM_candidates, axis=2), axis=1)
    VM = VM_candidates[np.arange(wall.shape[0]), nearest_face]
    distance = np.linalg.norm(wall - VM, axis=1, keepdims=True)
    return wall, VM, (wall - VM)/distance, distance


def create_case(spacing):
    output_dir = Path(__file__).resolve().parent/case_name(spacing)
    water = grid_points(WATER_BOUNDS, spacing)
    tank = create_tank_boundary(spacing)
    box = create_box_boundary(spacing)

    output_dir.mkdir(exist_ok=True)
    save_h5(output_dir/"water.h5", water, spacing, {"u": np.zeros_like(water)})
    for name, (wall, VM, normal, distance) in (("tank", tank), ("box", box)):
        save_h5(output_dir/f"wall_{name}.h5", wall, spacing, {"u": np.zeros_like(wall)})
        save_h5(output_dir/f"VM_{name}.h5", VM, spacing, {
            "dist_wall": distance,
            "normal_vector": normal,
        })
    save_h5(output_dir/"sensor.h5", SENSORS, spacing, with_properties=False)

    print(f"Saved DamBreak3D particles to {output_dir}")
    print(f"  water: {water.shape[0]}")
    print(f"  wall : {tank[0].shape[0] + box[0].shape[0]}")


def main():
    for spacing in PARTICLE_SPACINGS:
        create_case(spacing)


if __name__ == "__main__":
    main()
