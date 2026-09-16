import torch
from .dynamics_stabilization import cal_F_DS


def advective_dynamic_stabilizer(particle, operator, x2y, pressure_force, velocity):
    # variables (obj)
    u = getattr(particle, velocity)
    rho = getattr(particle, operator.key_rho)

    # variables (value)
    u_i = getattr(u, x2y.source)[:, :, None]
    u_j = getattr(u, x2y.target)[x2y.indices].permute(0, 2, 1)
    rho_i = getattr(rho, x2y.source)

    # weight functions
    D1_W_ij = operator.cal_D1_W_ij(x2y)
    V_j = operator.V_j

    # cal Delta W for ADS
    u_ij_dot_D1_W_ij_dt = torch.sum((u_j - u_i)*D1_W_ij, dim=1, keepdim=True)*particle.dt
    min_delta_W = torch.clamp(u_ij_dot_D1_W_ij_dt, max=0.0)
    del u_i, u_j, D1_W_ij, u_ij_dot_D1_W_ij_dt

    # cal F_DS with alpha_DS = 1.0
    F_DS_ij = cal_F_DS(particle, operator, x2y, pressure_force, particle.particle_spacing)

    # cal f_ADS
    F_DS_ij = V_j*F_DS_ij
    F_DS_ij = F_DS_ij*min_delta_W
    f_ADS = torch.sum(F_DS_ij, dim=2)/(rho_i + particle.eta) # (N, C)

    return f_ADS
