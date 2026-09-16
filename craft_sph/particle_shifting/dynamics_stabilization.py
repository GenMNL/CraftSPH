import torch


def cal_F_DS(particle, operator, x2y, pressure_force, d_ij):
    dt = particle.dt
    eta = particle.eta

    # variables (obj)
    f_p = getattr(particle, pressure_force)
    rho = getattr(particle, operator.key_rho)

    # variables (value)
    f_p_i = getattr(f_p, x2y.source)
    f_p_j = getattr(f_p, x2y.target)
    rho_i = getattr(rho, x2y.source)[:, :, None]
    rho_j = getattr(rho, x2y.target)[x2y.indices].permute(0, 2, 1)

    # unit vector of original relative distance vector
    e_ij_parallel = x2y.r_ij/(x2y.l2_r_ij + eta)

    # update position only using pressure gradient
    delta_xyz_ast_i = f_p_i*dt**2
    delta_xyz_ast_j = f_p_j*dt**2

    # cal relative distance of delta_r_ast
    delta_xyz_ast_i = delta_xyz_ast_i[:, :, None]
    delta_xyz_ast_j = delta_xyz_ast_j[x2y.indices].permute(0, 2, 1)
    delta_r_ast_ij = delta_xyz_ast_j - delta_xyz_ast_i
    del delta_xyz_ast_i, delta_xyz_ast_j

    # cal relative distance of updated position
    r_ast_ij = x2y.r_ij + delta_r_ast_ij
    l2_r_ast_ij = torch.sqrt(torch.sum(r_ast_ij**2, dim=1, keepdim=True))

    # cal parallel vector of r_ij_ast
    r_ij_ast_parallel = torch.sum(delta_r_ast_ij*e_ij_parallel, dim=1, keepdim=True)
    r_ij_ast_parallel = x2y.r_ij + r_ij_ast_parallel*e_ij_parallel
    l2_r_ij_ast_parallel = torch.sqrt(torch.sum(r_ij_ast_parallel**2, dim=1, keepdim=True))
    del delta_r_ast_ij

    # cal normal vector of r_ij_ast
    r_ij_ast_normal = r_ast_ij - r_ij_ast_parallel
    l2_r_ij_ast_normal = torch.sqrt(torch.sum(r_ij_ast_normal**2, dim=1, keepdim=True))
    del r_ast_ij, r_ij_ast_parallel, r_ij_ast_normal

    # cal F_DS
    PI_ij = torch.sqrt(d_ij**2 - l2_r_ij_ast_normal**2) - l2_r_ij_ast_parallel
    del l2_r_ij_ast_normal, l2_r_ij_ast_parallel

    PI_ij = PI_ij*rho_j/((rho_i + rho_j)*dt**2 + eta)
    F_DS_ij = rho_i*PI_ij*e_ij_parallel
    del rho_i, rho_j, PI_ij, e_ij_parallel

    mask = l2_r_ast_ij >= d_ij
    F_DS_ij = F_DS_ij.masked_fill(mask, 0.0)
    return F_DS_ij


def dynamic_stabilizer(particle, operator, x2y, pressure_force, alpha=0.2):
    # variables (obj)
    rho = getattr(particle, operator.key_rho)

    # variables (value)
    rho_i = getattr(rho, x2y.source)

    # weight functions
    W_ij = operator.cal_W_ij(x2y)
    V_j = operator.V_j

    # cal F_DS
    d_ij = (1 - alpha)*particle.particle_spacing
    F_DS_ij = cal_F_DS(particle, operator, x2y, pressure_force, d_ij)

    # cal f_DS
    F_DS_ij = V_j*F_DS_ij
    F_DS_ij = F_DS_ij*W_ij
    f_DS = -1*torch.sum(F_DS_ij, dim=2)/(rho_i + particle.eta) # (N, C)

    return f_DS
