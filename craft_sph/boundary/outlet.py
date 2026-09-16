import torch
from .inlet_and_outlet_module import _remove_object, _transfer_object


def import_particles_to_outlet(particle, outlet_key, source_key, outlet_surface, direction):
    outlet_surface = torch.tensor(outlet_surface, dtype=particle.dtype, device=particle.device).reshape(-1, particle.sim_dim)
    assert outlet_surface.shape[0] == particle.sim_dim

    # unit outlet normal
    normal = torch.tensor(direction, dtype=particle.dtype, device=particle.device).reshape(1, particle.sim_dim)
    normal = normal/(torch.linalg.norm(normal, dim=1, keepdim=True) + 1e-30)

    # select imported particles
    xyz = getattr(particle.xyz, source_key)
    outlet_projection = torch.min(torch.sum(outlet_surface*normal, dim=1, keepdim=True))
    outlet_distance = torch.sum(xyz*normal, dim=1, keepdim=True) - outlet_projection
    outlet_normal_mask = torch.squeeze(outlet_distance > 0, dim=1)

    # select particles inside outlet surface
    outlet_surface_mask = _inside_surface(xyz, outlet_surface, particle.sim_dim)
    outlet_mask = outlet_normal_mask & outlet_surface_mask

    # move to outlet
    num_imported = _transfer_object(
        particle,
        source_key=source_key,
        target_key=outlet_key,
        mask=outlet_mask,
    )
    return num_imported


def remove_particles_from_outlet(particle, outlet_key, outlet_surface, direction):
    # unit outlet normal
    outlet_surface = torch.tensor(outlet_surface, dtype=particle.dtype, device=particle.device).reshape(-1, particle.sim_dim)
    normal = torch.tensor(direction, dtype=particle.dtype, device=particle.device).reshape(1, particle.sim_dim)
    normal = normal/(torch.linalg.norm(normal, dim=1, keepdim=True) + 1e-30)

    # select removed particles
    xyz = getattr(particle.xyz, outlet_key)
    outlet_projection = torch.min(torch.sum(outlet_surface*normal, dim=1, keepdim=True))
    outlet_distance = torch.sum(xyz*normal, dim=1, keepdim=True) - outlet_projection
    remove_mask = torch.squeeze(outlet_distance >= particle.kernel_radius, dim=1)

    # remove from outlet
    num_removed = _remove_object(
        particle,
        target_key=outlet_key,
        mask=remove_mask,
    )
    return num_removed


def _inside_surface(xyz, surface, sim_dim):
    surface_origin = surface[0]

    if sim_dim == 2:
        # line coordinate
        surface_tangent = surface[1] - surface_origin
        surface_length2 = torch.sum(surface_tangent**2)
        assert surface_length2 > 0.0

        tangent_coordinate = torch.sum((xyz - surface_origin)*surface_tangent, dim=1)/surface_length2
        return (tangent_coordinate >= 0.0) & (tangent_coordinate <= 1.0)

    if sim_dim == 3:
        # surface coordinates
        surface_tangent1 = surface[1] - surface_origin
        surface_tangent2 = surface[2] - surface_origin
        surface_dot11 = torch.sum(surface_tangent1*surface_tangent1)
        surface_dot12 = torch.sum(surface_tangent1*surface_tangent2)
        surface_dot22 = torch.sum(surface_tangent2*surface_tangent2)
        surface_det = surface_dot11*surface_dot22 - surface_dot12**2
        assert surface_det > 0.0

        distance_from_origin = xyz - surface_origin
        surface_dot_x1 = torch.sum(distance_from_origin*surface_tangent1, dim=1)
        surface_dot_x2 = torch.sum(distance_from_origin*surface_tangent2, dim=1)
        tangent_coordinate1 = (surface_dot_x1*surface_dot22 - surface_dot_x2*surface_dot12)/surface_det
        tangent_coordinate2 = (surface_dot_x2*surface_dot11 - surface_dot_x1*surface_dot12)/surface_det

        return (
            (tangent_coordinate1 >= 0.0) & (tangent_coordinate1 <= 1.0)
            & (tangent_coordinate2 >= 0.0) & (tangent_coordinate2 <= 1.0)
        )

    raise ValueError(f"Unsupported sim_dim: {sim_dim}")
