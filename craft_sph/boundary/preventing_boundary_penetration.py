import torch


def cal_distance_from_boundary(particle, x2y, normal_vector, xyz_target):
    # variables (virtual marker)
    normal_boundary_i = getattr(normal_vector, x2y.source)[:, None, :]
    boundary_surface_i = getattr(particle.xyz, x2y.source)[:, None, :] - 0.5*particle.particle_spacing*normal_boundary_i
    xyz_target_j = xyz_target[x2y.indices]

    # positive distance means the target particle is outside the VM boundary surface
    distance_from_boundary = torch.sum((xyz_target_j - boundary_surface_i)*normal_boundary_i, dim=2)
    distance_from_boundary = torch.clamp(distance_from_boundary, min=0.0)

    # boundary neighbor particles
    valid_mask = torch.logical_not(torch.squeeze(x2y.unique_mask, dim=1))
    valid_mask = valid_mask & (torch.squeeze(x2y.l2_r_ij, dim=1) <= particle.kernel_radius)
    return distance_from_boundary, valid_mask, normal_boundary_i

def cal_correction(particle, x2y, distance_from_boundary, valid_mask, normal_boundary_i):
    sim_dim = particle.sim_dim
    dtype = particle.dtype
    device = particle.device
    num_target = getattr(particle.num, x2y.target)

    # use valid VM-target pairs
    pair_mask = valid_mask
    if not torch.any(pair_mask):
        return torch.zeros((num_target, sim_dim), dtype=dtype, device=device)

    # collect pair data
    pair_indices = torch.nonzero(pair_mask, as_tuple=False)
    source_indices = pair_indices[:, 0]
    target_indices = x2y.indices[pair_mask]
    penetration = distance_from_boundary[pair_mask]
    pair_distance = torch.squeeze(x2y.l2_r_ij, dim=1)[pair_mask]
    normal = normal_boundary_i[source_indices, 0, :]

    # use the nearest VM as the local boundary
    min_distance = torch.full((num_target,), torch.inf, dtype=dtype, device=device)
    min_distance.scatter_reduce_(0, target_indices, pair_distance, reduce="amin", include_self=True)

    # select near-boundary pairs per target
    near_distance = min_distance[target_indices] + 0.1*particle.particle_spacing
    near_mask = pair_distance <= near_distance
    target_indices = target_indices[near_mask]
    penetration = penetration[near_mask]
    normal = normal[near_mask]

    # check penetration near the nearest boundary
    penetration_mask = penetration > 0.0
    if not torch.any(penetration_mask):
        return torch.zeros((num_target, sim_dim), dtype=dtype, device=device)

    # keep penetrating near-boundary pairs
    target_indices = target_indices[penetration_mask]
    penetration = penetration[penetration_mask]
    normal = normal[penetration_mask]

    # average selected corrections
    correction = torch.zeros((num_target, sim_dim), dtype=dtype, device=device)
    correction_count = torch.zeros((num_target, 1), dtype=dtype, device=device)
    correction.index_add_(0, target_indices, penetration[:, None]*normal)
    correction_count.index_add_(0, target_indices, torch.ones((target_indices.shape[0], 1), dtype=dtype, device=device))

    return correction/(correction_count + particle.eta)


def remove_boundary_normal_velocity(particle, velocity_target, position_correction):
    correction_abs = torch.sqrt(torch.sum(position_correction**2, dim=1, keepdim=True))
    correction_normal = position_correction/(correction_abs + particle.eta)
    velocity_normal = torch.sum(velocity_target*correction_normal, dim=1, keepdim=True)

    # correct only particles moving deeper into the boundary
    boundary_passing = velocity_normal > 0.0
    position_correction = torch.where(boundary_passing, position_correction, 0.0)
    velocity_target = torch.where(boundary_passing,
                                  velocity_target - velocity_normal*correction_normal,
                                  velocity_target)
    return position_correction, velocity_target
