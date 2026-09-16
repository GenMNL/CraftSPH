from pathlib import Path

import h5py
import numpy as np


# Adjustable settings
PARTICLE_SPACING = 0.02
WALL_LAYERS = 3
FLUID_BOUNDS = ((0.0, 1.001), (0.0, 2.0))
TANK_BOUNDS = ((0.0, 1.0), (0.0, 2.0))
INTERFACE_HEIGHT = 1.0
INTERFACE_AMPLITUDE = 0.15
NU = np.sqrt(9.8)/420
HEAVY_RHO = 1.8
LIGHT_RHO = 1.0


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


def create_fluids():
    radius = 0.5*PARTICLE_SPACING
    (x_min, x_max), (y_min, y_max) = FLUID_BOUNDS
    x = np.arange(x_min + radius, x_max - radius, PARTICLE_SPACING)
    y = np.arange(y_min + radius, y_max + radius, PARTICLE_SPACING)
    all_xyz = points(x, y)

    interface = INTERFACE_HEIGHT - INTERFACE_AMPLITUDE*np.sin(2*np.pi*all_xyz[:, 0])
    heavy_mask = all_xyz[:, 1] > interface
    fluids = {"heavy": all_xyz[heavy_mask], "light": all_xyz[~heavy_mask]}

    total_volume = (x_max - x_min)*(y_max - y_min)
    count = all_xyz.shape[0]
    masses = {
        name: total_volume*(xyz.shape[0]/count)/xyz.shape[0]*rho
        for name, xyz, rho in (
            ("heavy", fluids["heavy"], HEAVY_RHO),
            ("light", fluids["light"], LIGHT_RHO),
        )
    }
    return fluids, masses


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
    return wall_xyz, {
        "xyz": VM_xyz,
        "normal_vector": offset/(distance + 1.0e-30),
        "dist_wall": distance,
    }


def split_boundary(wall_xyz, VM, light_xyz):
    split_height = light_xyz[:, 1].max()
    wall_heavy = wall_xyz[:, 1] > split_height
    VM_heavy = VM["xyz"][:, 1] > split_height
    return {
        "wall_heavy": {"xyz": wall_xyz[wall_heavy]},
        "wall_light": {"xyz": wall_xyz[~wall_heavy]},
        "VM_heavy": {key: value[VM_heavy] for key, value in VM.items()},
        "VM_light": {key: value[~VM_heavy] for key, value in VM.items()},
    }


def main():
    output_dir = Path(__file__).resolve().parent/case_name(PARTICLE_SPACING)
    metadata = {"sim_dim": 2, "particle_spacing": PARTICLE_SPACING}

    fluids, masses = create_fluids()
    wall_xyz, VM = create_boundary()
    boundary = split_boundary(wall_xyz, VM, fluids["light"])
    properties = {
        "heavy": {"nu": NU, "rho": HEAVY_RHO, "m": masses["heavy"]},
        "light": {"nu": NU, "rho": LIGHT_RHO, "m": masses["light"]},
    }

    output_dir.mkdir(exist_ok=True)
    for phase in ("heavy", "light"):
        save_h5(output_dir/f"{phase}.h5", metadata, properties[phase], {"xyz": fluids[phase]})
        save_h5(
            output_dir/f"wall_{phase}.h5",
            metadata,
            properties[phase],
            boundary[f"wall_{phase}"],
        )
        save_h5(output_dir/f"VM_{phase}.h5", metadata, properties[phase], boundary[f"VM_{phase}"])

    print(f"Saved RayleighTaylor particles to {output_dir}")
    print(f"  heavy: {fluids['heavy'].shape[0]}")
    print(f"  light: {fluids['light'].shape[0]}")
    wall_count = sum(
        boundary[f"wall_{phase}"]["xyz"].shape[0] for phase in ("heavy", "light")
    )
    print(f"  wall : {wall_count}")


if __name__ == "__main__":
    main()
