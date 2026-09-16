import torch


def artificial_viscosity(particle, operator, x2y, velocity:str, alpha, beta):
    # variables
    u = getattr(particle, velocity)
    u_i = getattr(u, x2y.source)[:, :, None] # (N, C, 1)
    u_j = getattr(u, x2y.target)[x2y.indices].permute(0, 2, 1) # (N, C, max_sampling)
    m = getattr(particle, operator.key_m)
    rho = getattr(particle, operator.key_rho)
    m_j = getattr(m, x2y.target)[x2y.indices].permute(0, 2, 1) # (N, 1, max_sampling)
    rho_i = getattr(rho, x2y.source)[:, :, None]
    rho_j = getattr(rho, x2y.target)[x2y.indices].permute(0, 2, 1) # (N, C, max_sampling)

    # cal relative distance
    u_ij = u_j - u_i # (N, C, max_sampling)
    rho_ij = (rho_j + rho_i)/2

    # cal mask
    r_ij_dot_u_ij = torch.sum(x2y.r_ij*u_ij, dim=1, keepdim=True)
    mask = (r_ij_dot_u_ij < 0).to(particle.dtype)

    # cal pi_ij
    mu_ij = particle.h*r_ij_dot_u_ij/(x2y.l2_r_ij**2 + 0.01*particle.h**2)
    pi_ij = (-alpha*particle.sound_speed*mu_ij + beta*mu_ij**2)/rho_ij
    pi_ij = mask*pi_ij

    # cal artificial viscosity
    f_artifitial_viscosity = m_j*pi_ij*operator.D1_W_ij
    f_artifitial_viscosity = -1*torch.sum(f_artifitial_viscosity, dim=2) # (N, C)

    return f_artifitial_viscosity
