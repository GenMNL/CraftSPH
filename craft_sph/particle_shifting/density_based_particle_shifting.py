import torch


def density_based_particle_shifting(particle, operator, x2y, density_SPH:str, R_p, n_p, C_vol):

    # variables
    rho_initial = getattr(particle, f"{operator.key_rho}_initial")
    rho_initial_i = getattr(rho_initial, x2y.source)
    rho_SPH = getattr(particle, density_SPH)
    rho_SPH_i = getattr(rho_SPH, x2y.source)

    # new variables
    d_x = torch.tensor(particle.particle_spacing, dtype=particle.dtype, device=particle.device)
    particle.add_variable(particle, "_tmp_x2y")
    particle._tmp_x2y.l2_r_ij = d_x
    particle._tmp_x2y.unique_mask = torch.tensor([False], dtype=torch.bool, device=particle.device)

    # weight functions
    W_d_x = operator.cal_W_ij(particle._tmp_x2y)
    W_ij = operator.cal_W_ij(x2y)
    D1_W_ij = operator.cal_D1_W_ij(x2y)
    V_j = operator.V_j

    # psi (density error)
    psi_i = rho_SPH_i/(rho_initial_i + particle.eta) - 1

    # mask
    splash = getattr(particle.splash, x2y.source)
    free_surface = getattr(particle.free_surface, x2y.source)
    psi_i = psi_i.masked_fill((free_surface | splash), 0.0)

    # add psi as temporary variable
    particle.add_variable(particle, "_tmp", order=0, dtype="float")
    setattr(particle._tmp, x2y.source, psi_i)

    # psi_ij
    psi_j = getattr(particle._tmp, x2y.target)[x2y.indices].permute(0, 2, 1)
    psi_ij = psi_j - psi_i[:, :, None]

    # grad psi
    zeta_ij = 1 + R_p*((W_ij/W_d_x)**n_p)
    grad_psi = V_j*psi_ij*zeta_ij*D1_W_ij  # (N, neigh, dim)
    grad_psi = torch.sum(grad_psi, dim=2) # (N, dim)

    # shift (volume correction)
    delta_r_vol = -1*C_vol*(d_x**2)*grad_psi

    # remove splash
    delta_r_vol = delta_r_vol.masked_fill(splash, 0.0)

    return delta_r_vol
