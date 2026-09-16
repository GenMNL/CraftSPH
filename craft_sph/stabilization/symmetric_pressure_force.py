import torch


def symmetric_pressure_force(particle, operator, x2y, pressure:str):
    # variables
    m = getattr(particle, operator.key_m)
    rho = getattr(particle, operator.key_rho)
    m_j = getattr(m, x2y.target)[x2y.indices].permute(0, 2, 1) # (N, 1, max_sampling)
    rho_i = getattr(rho, x2y.source)[:, :, None]
    rho_j = getattr(rho, x2y.target)[x2y.indices].permute(0, 2, 1) # (N, C, max_sampling)
    p = getattr(particle, pressure)
    p_i = getattr(p, x2y.source)[:, :, None]
    p_j = getattr(p, x2y.target)[x2y.indices].permute(0, 2, 1) # (N, C, max_sampling)

    # cal force
    f_p = (p_i/(rho_i**2 + particle.eta) + p_j/(rho_j**2 + particle.eta))
    f_p = m_j*f_p*operator.D1_W_ij
    f_p = -1*torch.sum(f_p , dim=2) # (N, C)
    return f_p
