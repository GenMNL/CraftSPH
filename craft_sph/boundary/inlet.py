import torch
from .inlet_and_outlet_module import _append_object, _transfer_object


def add_particle_to_inlet(particle, inlet_key, inlet_surface, direction):
    # unit inlet normal
    direction = torch.tensor(direction, dtype=particle.dtype, device=particle.device).reshape(1, particle.sim_dim)
    normal = direction/(torch.linalg.norm(direction, dim=1, keepdim=True) + 1e-30)

    # distance from inlet surface
    inlet_surface = torch.tensor(inlet_surface, dtype=particle.dtype, device=particle.device).reshape(-1, particle.sim_dim)
    inlet_projection = torch.min(torch.sum(inlet_surface*normal, dim=1, keepdim=True))
    inlet_distance = torch.sum(getattr(particle.xyz, inlet_key)*normal, dim=1, keepdim=True) - inlet_projection

    inlet_mask = torch.squeeze(inlet_distance > 0.0, dim=1)
    if not torch.any(inlet_mask):
        return 0 # num_added = 0

    # refill inlet buffer
    distance_to_inlet = round(particle.kernel_radius / particle.particle_spacing)*particle.particle_spacing
    inlet_xyz = getattr(particle.xyz, inlet_key)[inlet_mask] - distance_to_inlet*normal

    # append new inlet rows
    _append_object(
        particle,
        target_key=inlet_key,
        num_new=inlet_xyz.shape[0],
        values={"xyz": inlet_xyz},
        copy_from_key=inlet_key,
    )
    num_added = inlet_xyz.shape[0]
    return num_added


def export_particles_to_x(particle, inlet_key, target_key, inlet_surface, direction):
    # source inlet particles
    xyz = getattr(particle.xyz, inlet_key)
    if xyz.shape[0] == 0:
        return 0 # num_exported = 0

    # unit inlet normal
    direction = torch.tensor(direction, dtype=particle.dtype, device=particle.device).reshape(1, particle.sim_dim)
    normal = direction/(torch.linalg.norm(direction, dim=1, keepdim=True) + 1e-30)

    # select exported particles
    inlet_surface = torch.tensor(inlet_surface, dtype=particle.dtype, device=particle.device).reshape(-1, particle.sim_dim)
    inlet_projection = torch.min(torch.sum(inlet_surface*normal, dim=1, keepdim=True))
    inlet_distance = torch.sum(xyz*normal, dim=1, keepdim=True) - inlet_projection
    export_mask = torch.squeeze(inlet_distance > 0.0, dim=1)

    # move to target
    num_exported = _transfer_object(
        particle,
        source_key=inlet_key,
        target_key=target_key,
        mask=export_mask,
    )
    return num_exported
