import torch


def xsph(particle, operator, x2y, phi:str, epsilon):
    # variables
    phi = getattr(particle, phi)
    phi_i = getattr(phi, x2y.source) # (N, C)
    phi_j = getattr(phi, x2y.target)[x2y.indices].permute(0, 2, 1) # (N, C, max_sampling)
    phi_ij = phi_j - phi_i[:, :, None] # (N, C, max_sampling)

    # cal delta
    delta_phi = operator.V_j*phi_ij*operator.W_ij
    delta_phi = torch.sum(delta_phi, dim=2) # (N, C)

    # update
    phi_xsph = phi_i + epsilon*delta_phi
    return phi_xsph
