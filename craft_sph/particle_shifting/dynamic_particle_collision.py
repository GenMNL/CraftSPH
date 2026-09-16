import torch


def dynamic_particle_collision(particle, operator, x2y, collision, repulsion, velocity, pressure, pmax, pmin, lamb):
    assert collision or repulsion, "At least one of collision or repulsion must be True."
    assert not repulsion or pressure is not None, "pressure is required when repulsion is True."
    assert not repulsion or (pmax is not None and pmin is not None), "pmax and pmin are required when repulsion is True."

    dt = particle.dt
    eta = particle.eta
    d_p = particle.particle_spacing

    # variables (obj)
    u = getattr(particle, velocity)
    m = getattr(particle, operator.key_m)

    # variables (value)
    u_i = getattr(u, x2y.source)[:, :, None]
    u_j = getattr(u, x2y.target)[x2y.indices].permute(0, 2, 1)
    m_i = getattr(m, x2y.source)[:, :, None]
    m_j = getattr(m, x2y.target)[x2y.indices].permute(0, 2, 1)

    # cal collision velocity
    r_ij_square = x2y.l2_r_ij**2
    u_ij = u_j - u_i
    u_ij_dot_r_ij = torch.sum(u_ij*x2y.r_ij, dim=1, keepdim=True)

    # cal dynamic coefficients
    valid_mask = (~x2y.unique_mask) & (x2y.l2_r_ij < d_p)
    q = x2y.l2_r_ij/d_p
    w_ij = ((1.0 - q)**4)*(4.0*q + 1.0)
    w_ij = w_ij.masked_fill(~valid_mask, 0.0)

    chi_ij = torch.sqrt(w_ij/0.1875)
    kappa_ij = chi_ij.masked_fill(q < 0.5, 1.0)

    approaching_mask = valid_mask & (u_ij_dot_r_ij < 0.0)
    delta_u_DPC = 0.0

    # cal collision term
    if collision == True:
        u_coll_ij = u_ij_dot_r_ij*x2y.r_ij/(r_ij_square + eta**2)
        u_coll_ij = u_coll_ij.masked_fill(~approaching_mask, 0.0)
        collision_term = kappa_ij*(2.0*m_j/(m_i + m_j))*u_coll_ij

        # update
        delta_u_DPC = delta_u_DPC + torch.sum(collision_term, dim=2)
        del u_coll_ij, collision_term
    del u_i, u_j, u_ij, u_ij_dot_r_ij, kappa_ij

    # cal repulsive term
    if repulsion == True:
        rho = getattr(particle, operator.key_rho)
        p = getattr(particle, pressure)
        p_i = getattr(p, x2y.source)[:, :, None]
        p_j = getattr(p, x2y.target)[x2y.indices].permute(0, 2, 1)
        rho_i = getattr(rho, x2y.source)[:, :, None]
        rho_j = getattr(rho, x2y.target)[x2y.indices].permute(0, 2, 1)

        p_ij = lamb*torch.abs(p_i + p_j)
        p_ij = torch.clamp(p_ij, min=pmin, max=lamb*pmax)
        p_b_ij = p_ij*chi_ij

        V_i = m_i/rho_i
        V_j = m_j/rho_j
        phi_ij = valid_mask & ~approaching_mask

        repulsive_term = phi_ij*(2.0*V_j/(V_i + V_j))
        repulsive_term = -1*repulsive_term*p_b_ij*x2y.r_ij
        repulsive_term = repulsive_term/(r_ij_square + eta**2)
        repulsive_term = dt*repulsive_term/rho_i
        delta_u_DPC = delta_u_DPC + torch.sum(repulsive_term, dim=2)
        del repulsive_term
    del chi_ij, m_i, m_j, valid_mask

    return delta_u_DPC
