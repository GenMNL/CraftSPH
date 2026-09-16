import torch


def _object_keys(particle, key):
    if key in particle.object_sets:
        return particle.object_sets[key]
    return [key]


def boundary_damping(particle, x2y):
    source_keys = set(_object_keys(particle, x2y.source))
    target_keys = _object_keys(particle, x2y.target)
    boundary_keys = [key for key in target_keys if key not in source_keys]

    if len(boundary_keys) == 0:
        return torch.ones((x2y.num_source, 1), dtype=particle.dtype, device=particle.device)

    target_mask = torch.zeros((x2y.num_target,), dtype=torch.bool, device=particle.device)
    offset = 0
    for key in target_keys:
        num = getattr(particle.num, key)
        if key in boundary_keys:
            target_mask[offset:offset + num] = True
        offset += num

    boundary_mask = target_mask[x2y.indices][:, None, :]
    valid_mask = torch.logical_not(x2y.unique_mask) & boundary_mask

    distance = x2y.l2_r_ij.masked_fill(~valid_mask, torch.inf)
    distance = torch.min(distance, dim=2)[0]

    damping = 1.0 - torch.exp(-distance/particle.kernel_radius)
    damping = damping.masked_fill(torch.isinf(distance), 1.0)
    return damping


def vortex_viscosity(particle, operator, x2y, velocity:str, Cs):
    # variables
    m = getattr(particle, operator.key_m)
    rho = getattr(particle, operator.key_rho)
    m_j = getattr(m, x2y.target)[x2y.indices].permute(0, 2, 1) # (N, 1, max_sampling)
    rho_i = getattr(rho, x2y.source)[:, :, None]
    rho_j = getattr(rho, x2y.target)[x2y.indices].permute(0, 2, 1) # (N, C, max_sampling)
    u = getattr(particle, velocity)
    u_i = getattr(u, x2y.source)[:, :, None] # (N, C, 1)
    u_j = getattr(u, x2y.target)[x2y.indices].permute(0, 2, 1) # (N, C, max_sampling)

    # relative and l2 of velocity
    u_ij = u_j - u_i # (N, C, max_sampling)
    l2_u_ij = torch.sum(u_ij**2, dim=1, keepdim=True) # (N, 1, N)
    del u_i, u_j, u_ij

    # cal vortex viscosity
    S = x2y.r_ij*operator.D1_W_ij
    S = torch.sum((S), dim=1, keepdim=True) # (N, 1, N)
    S = S*l2_u_ij
    del l2_u_ij

    rho_sum = rho_i + rho_j
    S = S*rho_sum
    del rho_sum

    rho_prod = rho_i*rho_j
    rho_prod = rho_prod*x2y.l2_r_ij**2
    rho_prod = rho_prod + particle.eta
    S = m_j*S/rho_prod
    del rho_prod, m_j, rho_i, rho_j

    S = torch.sum(S, dim=2)/2 # (N, 1)

    S = torch.clamp(S, min=0) # avoid Nan
    nu_T = ((Cs*particle.h)**2)*torch.sqrt(S)

    return nu_T
