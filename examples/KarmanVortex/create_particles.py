import math
from pathlib import Path

import h5py
import numpy as np


# Adjustable settings
PARTICLE_SPACING = 5.0e-4
WALL_LAYERS = 2
DOMAIN_BOUNDS = ((-0.1, 0.4), (-0.2, 0.2))
CYLINDER_DIAMETER = 2.0e-2
RHO = 1000.0
NU = 9.8e-7
REYNOLDS_NUMBER = 100.0


def case_name(value):
    mantissa, exponent = f"{value:.12e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def points(x, y):
    grid = np.meshgrid(x, y)
    return np.column_stack((grid[0].ravel(), grid[1].ravel()))


def velocity(xyz):
    speed = REYNOLDS_NUMBER*NU/CYLINDER_DIAMETER
    return np.column_stack((np.full(xyz.shape[0], speed), np.zeros(xyz.shape[0])))


def save_h5(path, metadata, properties, tensors):
    with h5py.File(path, "w") as file:
        for name, attributes in (("metadata", metadata), ("properties", properties)):
            group = file.create_group(name)
            for key, value in attributes.items():
                group.attrs[key] = value
        group = file.create_group("tensor")
        for key, value in tensors.items():
            group.create_dataset(key, data=value, compression="gzip", compression_opts=4)


def create_circular_fluid(radius):
    rings = []
    for layer in range(8):
        ring_radius = radius + (layer + 0.5)*PARTICLE_SPACING
        count = max(8, math.ceil(2.0*math.pi*ring_radius/PARTICLE_SPACING))
        theta = np.linspace(0.0, 2.0*math.pi, count, endpoint=False)
        if layer % 2:
            theta += math.pi/count
        rings.append(ring_radius*np.column_stack((np.cos(theta), np.sin(theta))))
    return np.concatenate(rings)


def cell_buckets(xyz, cell_size):
    buckets = {}
    for index, cell in enumerate(np.floor(xyz/cell_size).astype(np.int64)):
        buckets.setdefault(tuple(cell), []).append(index)
    return buckets


def neighbor_indices(xyz_i, buckets, cell_size):
    cell = np.floor(xyz_i/cell_size).astype(np.int64)
    indices = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            indices.extend(buckets.get((cell[0] + dx, cell[1] + dy), ()))
    return np.asarray(indices, dtype=np.int64)


def relax_transition(xyz, cylinder_radius, circular_radius, fixed_count):
    spacing = PARTICLE_SPACING
    support_radius = 4.0*spacing
    support_radius2 = support_radius**2
    kernel_at_spacing = (1.0 - spacing/support_radius)**3
    smooth_min = circular_radius - 6.0*spacing
    smooth_max = circular_radius + 6.0*spacing
    xyz = xyz.copy()

    for _ in range(300):
        radius = np.linalg.norm(xyz, axis=1)
        target = (radius >= smooth_min) & (radius <= smooth_max)
        target[:fixed_count] = False
        if not np.any(target):
            break

        buckets = cell_buckets(xyz, support_radius)
        updated = xyz.copy()
        for index in np.where(target)[0]:
            neighbors = neighbor_indices(xyz[index], buckets, support_radius)
            if neighbors.size == 0:
                continue

            relative = xyz[neighbors] - xyz[index]
            distance2 = np.sum(relative*relative, axis=1)
            inside = (distance2 > 1.0e-30) & (distance2 < support_radius2)
            if not np.any(inside):
                continue

            relative = relative[inside]
            distance = np.sqrt(distance2[inside])
            q = distance/support_radius
            kernel = (1.0 - q)**3
            kernel_gradient = 3.0*(1.0 - q)[:, None]**2*relative/(distance[:, None] + 1.0e-30)
            correction = 1.0 + 0.2*(kernel/kernel_at_spacing)**4
            displacement = -np.mean(correction[:, None]*kernel_gradient, axis=0)*spacing
            norm = np.linalg.norm(displacement)
            if norm > 0.5*spacing:
                displacement *= 0.5*spacing/(norm + 1.0e-30)
            updated[index] = xyz[index] + displacement

        new_radius = np.linalg.norm(updated, axis=1, keepdims=True)
        inside_cylinder = new_radius[:, 0] < cylinder_radius + 0.5*spacing
        updated[inside_cylinder] *= (
            cylinder_radius + 0.5*spacing
        )/(new_radius[inside_cylinder] + 1.0e-30)
        updated[:fixed_count] = xyz[:fixed_count]
        xyz = updated

    return xyz


def create_fluid():
    spacing = PARTICLE_SPACING
    radius = 0.5*CYLINDER_DIAMETER
    (x_min, x_max), (y_min, y_max) = DOMAIN_BOUNDS

    circular = create_circular_fluid(radius)
    circular_radius = radius + 8*spacing
    rectangular = points(
        np.arange(x_min + 0.5*spacing, x_max, spacing),
        np.arange(y_min + 0.5*spacing, y_max, spacing),
    )
    rectangular = rectangular[
        np.linalg.norm(rectangular, axis=1) >= circular_radius + 0.5*spacing
    ]
    xyz = np.concatenate((circular, rectangular))
    return relax_transition(xyz, radius, circular_radius, circular.shape[0])


def create_open_boundaries():
    spacing = PARTICLE_SPACING
    radius = 0.5*spacing
    depth = WALL_LAYERS*spacing
    (x_min, x_max), (y_min, y_max) = DOMAIN_BOUNDS
    y = np.arange(y_min + radius, y_max, spacing)
    return {
        "inlet": points(np.arange(x_min - depth + radius, x_min, spacing), y),
        "outlet": points(np.arange(x_max + radius, x_max + depth, spacing), y),
    }


def create_side_boundary():
    spacing = PARTICLE_SPACING
    radius = 0.5*spacing
    depth = WALL_LAYERS*spacing
    (x_min, x_max), (y_min, y_max) = DOMAIN_BOUNDS

    x = np.arange(x_min - depth + radius, x_max + depth, spacing)
    lower = points(x, y_min - (np.arange(WALL_LAYERS) + 0.5)*spacing)
    upper = points(x, y_max + (np.arange(WALL_LAYERS) + 0.5)*spacing)
    wall_xyz = np.concatenate((lower, upper))
    VM_xyz = wall_xyz.copy()
    VM_xyz[:lower.shape[0], 1] = y_min
    VM_xyz[lower.shape[0]:, 1] = y_max

    offset = wall_xyz - VM_xyz
    distance = np.linalg.norm(offset, axis=1, keepdims=True)
    return {
        "wall": {"xyz": wall_xyz, "u": np.zeros_like(wall_xyz)},
        "VM": {
            "xyz": VM_xyz,
            "normal_vector": offset/(distance + 1.0e-30),
            "dist_wall": distance,
        },
    }


def create_cylinder_boundary():
    spacing = PARTICLE_SPACING
    radius = 0.5*CYLINDER_DIAMETER
    walls, VMs, normals, distances = [], [], [], []

    for layer in range(WALL_LAYERS):
        distance = (layer + 0.5)*spacing
        wall_radius = radius - distance
        if wall_radius <= 0.0:
            continue
        count = max(8, math.ceil(2.0*math.pi*wall_radius/spacing))
        theta = np.linspace(0.0, 2.0*math.pi, count, endpoint=False)
        outward = np.column_stack((np.cos(theta), np.sin(theta)))
        wall = wall_radius*outward
        VM = radius*outward
        offset = wall - VM
        actual_distance = np.linalg.norm(offset, axis=1, keepdims=True)
        walls.append(wall)
        VMs.append(VM)
        normals.append(offset/(actual_distance + 1.0e-30))
        distances.append(actual_distance)

    if not walls:
        raise ValueError("Particle spacing is too large for the cylinder wall.")
    return {
        "wall": {"xyz": np.concatenate(walls)},
        "VM": {
            "xyz": np.concatenate(VMs),
            "normal_vector": np.concatenate(normals),
            "dist_wall": np.concatenate(distances),
        },
    }


def main():
    spacing = PARTICLE_SPACING
    output_dir = Path(__file__).resolve().parent/case_name(spacing)
    (x_min, x_max), (y_min, y_max) = DOMAIN_BOUNDS
    speed = REYNOLDS_NUMBER*NU/CYLINDER_DIAMETER
    metadata = {
        "sim_dim": 2,
        "particle_spacing": spacing,
        "diameter": CYLINDER_DIAMETER,
        "d0_ratio": CYLINDER_DIAMETER/spacing,
        "reynolds_number": REYNOLDS_NUMBER,
        "inlet_velocity": speed,
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "wall_layers": WALL_LAYERS,
        "cylinder_wall_layers": WALL_LAYERS,
        "circular_fluid_layers": 8,
        "transition_width": 6.0,
        "initial_ops_iterations": 300,
        "initial_ops_coefficient": 1.0,
    }
    properties = {"m": RHO*spacing**2, "nu": NU, "rho": RHO}

    fluid_xyz = create_fluid()
    open_boundary = create_open_boundaries()
    side = create_side_boundary()
    cylinder = create_cylinder_boundary()
    tensors = {
        "fluid": {"xyz": fluid_xyz, "u": velocity(fluid_xyz)},
        "inlet": {"xyz": open_boundary["inlet"], "u": velocity(open_boundary["inlet"])},
        "outlet": {"xyz": open_boundary["outlet"], "u": velocity(open_boundary["outlet"])},
        "wall_side": side["wall"],
        "VM_side": side["VM"],
        "wall_cylinder": {
            "xyz": cylinder["wall"]["xyz"],
            "u": np.zeros_like(cylinder["wall"]["xyz"]),
        },
        "VM_cylinder": cylinder["VM"],
    }

    output_dir.mkdir(exist_ok=True)
    for name, values in tensors.items():
        save_h5(output_dir/f"{name}.h5", metadata, properties, values)

    print(f"Saved KarmanVortex particles to {output_dir}")
    print(f"  D/d0 : {CYLINDER_DIAMETER/spacing:.6e}")
    print(f"  Re   : {REYNOLDS_NUMBER:.6e}")
    for name, values in tensors.items():
        print(f"  {name:<13}: {values['xyz'].shape[0]}")


if __name__ == "__main__":
    main()
