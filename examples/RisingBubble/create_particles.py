from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree
import torch


# Adjustable settings
PARTICLE_SPACING = 0.005
WALL_LAYERS = 3
DOMAIN_BOUNDS = ((0.0, 1.0), (0.0, 2.0))
BUBBLE_CENTER = np.array([0.5, 0.5])
BUBBLE_RADIUS = 0.25
RING_JOIN_RADIUS = 0.30
BUBBLE_RHO = 100.0
OUTER_RHO = 1000.0
NU = 0.01

# Fixed OPS settings
_OPS_ITERATIONS = 1000
_OPS_C_SHIFT = 0.1
_OPS_R_P = 0.02
_OPS_N_P = 4
_OPS_SHIFT_LIMIT = 0.2


def case_name(value):
    mantissa, exponent = f"{value:.12e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def points(x, y):
    grid = np.meshgrid(x, y)
    return np.stack(grid, axis=-1).reshape(-1, 2)


def ring_layout():
    spacing = PARTICLE_SPACING
    radial_spacing = BUBBLE_RADIUS/(round(BUBBLE_RADIUS/spacing) - 0.5)
    layout = [(0.0, 1)]
    total = 1

    for layer in range(1, round(RING_JOIN_RADIUS/radial_spacing + 0.5)):
        next_total = 1 + 6*round(
            (np.pi*((layer + 0.5)*radial_spacing/spacing)**2 - 1)/6
        )
        count = next_total - total
        radius = spacing*np.sqrt((total + count/2)/np.pi)
        layout.append((radius, count))
        total = next_total
    return layout


def create_initial_particles():
    spacing = PARTICLE_SPACING
    (x_min, x_max), (y_min, y_max) = DOMAIN_BOUNDS

    rings = []
    for radius, count in ring_layout():
        angle = np.arange(count)*2*np.pi/count
        rings.append(
            BUBBLE_CENTER
            + radius*np.column_stack((np.cos(angle), np.sin(angle)))
        )
    circular = np.concatenate(rings)

    x = np.arange(x_min + 0.5*spacing, x_max, spacing)
    y = np.arange(y_min + 0.5*spacing, y_max, spacing)
    grid = points(x, y)
    circular_edge = spacing*np.sqrt(circular.shape[0]/np.pi)
    grid = grid[np.linalg.norm(grid - BUBBLE_CENTER, axis=1) >= circular_edge]
    fluid = np.concatenate((circular, grid))
    bubble = np.linalg.norm(fluid - BUBBLE_CENTER, axis=1) < BUBBLE_RADIUS

    layers = (np.arange(WALL_LAYERS) + 0.5)*spacing
    side = np.concatenate((points(x_min - layers, y), points(x_max + layers, y)))
    extended_x = np.arange(
        x_min - WALL_LAYERS*spacing + 0.5*spacing,
        x_max + WALL_LAYERS*spacing,
        spacing,
    )
    top_bottom = np.concatenate((
        points(extended_x, y_min - layers),
        points(extended_x, y_max + layers),
    ))
    return fluid, bubble, side, top_bottom


def kernel(distance):
    support = 3.3*PARTICLE_SPACING
    shape = torch.clamp(1.0 - distance/support, min=0.0)
    return 10.0/(np.pi*support**2)*shape**3


def neighbor_data(tree, xyz, sources):
    support = 3.3*PARTICLE_SPACING
    distance, indices = tree.query(xyz[sources], k=64, distance_upper_bound=support)
    if np.isfinite(distance[:, -1]).any():
        raise RuntimeError("More than 64 neighbors were found within the kernel support.")

    valid = np.isfinite(distance)
    indices = np.where(valid, indices, 0)
    relative = torch.as_tensor(xyz[indices] - xyz[sources, None], dtype=torch.float64)
    distance = torch.as_tensor(np.where(valid, distance, support), dtype=torch.float64)
    return relative, distance, torch.as_tensor(valid)


def ops_shift(xyz, active):
    spacing = PARTICLE_SPACING
    support = 3.3*spacing
    eta = 0.0001*(1.1*spacing/2)**2
    relative, distance, valid = neighbor_data(cKDTree(xyz), xyz, active)

    shape = torch.clamp(1.0 - distance/support, min=0.0)
    weight = kernel(distance)
    weight_at_spacing = kernel(torch.tensor(spacing, dtype=torch.float64))
    gradient = (
        30.0/(np.pi*support**3)
        * shape[..., None]**2
        * relative/(distance[..., None] + eta)
    )
    gradient[~valid] = 0.0

    # Full OPS diffusion: grad(C) = sum(V_j zeta_ij grad(W_ij)).
    correction = 1.0 + _OPS_R_P*(weight/weight_at_spacing)**_OPS_N_P
    concentration_gradient = torch.sum(
        spacing**2*correction[..., None]*gradient, dim=1
    )
    shift = -_OPS_C_SHIFT*spacing**2*concentration_gradient
    length = torch.linalg.vector_norm(shift, dim=1, keepdim=True)
    return shift*torch.clamp(_OPS_SHIFT_LIMIT*spacing/(length + eta), max=1.0)


def relax(xyz, fluid_count):
    spacing = PARTICLE_SPACING
    fluid_radius = np.linalg.norm(xyz[:fluid_count] - BUBBLE_CENTER, axis=1)
    active = np.flatnonzero(fluid_radius < RING_JOIN_RADIUS + 20*spacing)
    mobility = np.clip(
        (RING_JOIN_RADIUS + 20*spacing - fluid_radius[active])/(8*spacing),
        0.0,
        1.0,
    )
    mobility = mobility**2*(3.0 - 2.0*mobility)

    constrained_rings = []
    start = 0
    for radius, count in ring_layout():
        if radius >= RING_JOIN_RADIUS - 6*spacing:
            break
        stop = start + count
        if radius > 10*spacing:
            constrained_rings.append(slice(start, stop))
        start = stop

    for step in range(_OPS_ITERATIONS):
        shift = ops_shift(xyz, active).numpy()*mobility[:, None]
        for ring in constrained_rings:
            relative = xyz[ring] - BUBBLE_CENTER
            normal = relative/np.linalg.norm(relative, axis=1, keepdims=True)
            radial_shift = np.mean(np.sum(shift[ring]*normal, axis=1))
            shift[ring] = radial_shift*normal
        xyz[active] += shift

        if (step + 1) % 50 == 0:
            max_shift = np.linalg.norm(shift, axis=1).max()/spacing
            print(f"OPS {step + 1}: max shift/dx = {max_shift:.3e}", flush=True)
    return xyz


def concentration(xyz, fluid_count):
    tree = cKDTree(xyz)
    values = []
    for start in range(0, fluid_count, 4000):
        sources = np.arange(start, min(start + 4000, fluid_count))
        _, distance, _ = neighbor_data(tree, xyz, sources)
        values.append((PARTICLE_SPACING**2*kernel(distance).sum(dim=1)).numpy())
    return np.concatenate(values)


def check_quality(xyz, bubble):
    fluid_count = bubble.shape[0]
    density = concentration(xyz, fluid_count)
    radius = np.linalg.norm(xyz[:fluid_count] - BUBBLE_CENTER, axis=1)
    far = radius > RING_JOIN_RADIUS + 12*PARTICLE_SPACING
    relative_density = density/density[far].mean()
    nearest = cKDTree(xyz).query(xyz[:fluid_count], k=2)[0][:, 1]
    phase_difference = abs(
        relative_density[bubble].mean() - relative_density[~bubble].mean()
    )

    assert radius[bubble].max() < BUBBLE_RADIUS < radius[~bubble].min()
    assert nearest.min() > 0.6*PARTICLE_SPACING
    assert phase_difference < 1.0e-3
    assert np.max(np.abs(relative_density - 1.0)) < 2.0e-2
    print(f"Maximum concentration error: {np.max(np.abs(relative_density - 1.0)):.3%}")
    print(f"Phase-average difference    : {phase_difference:.3%}")


def save_h5(path, xyz, rho, wall=None):
    with h5py.File(path, "x") as file:
        file.create_group("metadata").attrs.update(
            sim_dim=2,
            particle_spacing=PARTICLE_SPACING,
            num_particles=xyz.shape[0],
        )
        file.create_group("properties").attrs.update(
            rho=rho,
            nu=NU,
            m=rho*PARTICLE_SPACING**2,
        )
        tensors = {"xyz": xyz}
        if wall is None:
            tensors["u"] = np.zeros_like(xyz)
        else:
            displacement = wall - xyz
            distance = np.linalg.norm(displacement, axis=1, keepdims=True)
            tensors.update(dist_wall=distance, normal_vector=displacement/distance)
        group = file.create_group("tensor")
        for name, values in tensors.items():
            group.create_dataset(name, data=values, compression="gzip")


def main():
    output_dir = Path(__file__).resolve().parent/f"case1_{case_name(PARTICLE_SPACING)}"
    filenames = (
        "bubble.h5", "outer.h5", "wall_side.h5", "wall_top_bottom.h5",
        "VM_side.h5", "VM_top_bottom.h5",
    )
    existing = [output_dir/name for name in filenames if (output_dir/name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing files in {output_dir}")

    torch.set_num_threads(4)
    fluid, bubble, side, top_bottom = create_initial_particles()
    xyz = np.concatenate((fluid, side, top_bottom))
    relax(xyz, fluid.shape[0])
    fluid = xyz[:fluid.shape[0]]
    check_quality(xyz, bubble)

    output_dir.mkdir(exist_ok=True)
    save_h5(output_dir/"bubble.h5", fluid[bubble], BUBBLE_RHO)
    save_h5(output_dir/"outer.h5", fluid[~bubble], OUTER_RHO)
    save_h5(output_dir/"wall_side.h5", side, OUTER_RHO)
    save_h5(output_dir/"wall_top_bottom.h5", top_bottom, OUTER_RHO)

    lower = np.array([DOMAIN_BOUNDS[0][0], DOMAIN_BOUNDS[1][0]])
    upper = np.array([DOMAIN_BOUNDS[0][1], DOMAIN_BOUNDS[1][1]])
    save_h5(output_dir/"VM_side.h5", np.clip(side, lower, upper), OUTER_RHO, wall=side)
    save_h5(
        output_dir/"VM_top_bottom.h5",
        np.clip(top_bottom, lower, upper),
        OUTER_RHO,
        wall=top_bottom,
    )
    print(f"Saved RisingBubble particles to {output_dir}")


if __name__ == "__main__":
    main()
