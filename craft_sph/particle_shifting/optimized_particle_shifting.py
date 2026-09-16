import torch
from .utils import remove_normal_component


def optimized_particle_shifting(particle, operator, x2y, R_p, n_p, C_shift):
    # variables
    d_x = torch.tensor(particle.particle_spacing, dtype=particle.dtype, device=particle.device)
    particle.add_variable(particle, "_tmp_x2y")
    particle._tmp_x2y.l2_r_ij = d_x
    particle._tmp_x2y.unique_mask = torch.tensor([False], dtype=torch.bool, device=particle.device)

    # weight functions
    W_d_x = operator.cal_W_ij(particle._tmp_x2y)
    W_ij = operator.cal_W_ij(x2y)
    D1_W_ij = operator.cal_D1_W_ij(x2y)
    V_j = operator.V_j

    # cal concentration gradient
    zeta_ij = 1 + R_p*((W_ij/W_d_x)**n_p)
    grad_C = V_j*zeta_ij*D1_W_ij
    grad_C = torch.sum(grad_C, dim=2)
    delta_r = -1*C_shift*grad_C*d_x**2

    # mask
    normal_vector = getattr(particle.normal_vector, x2y.source)
    splash = getattr(particle.splash, x2y.source)
    free_surface = getattr(particle.free_surface, x2y.source)
    sub_free_surface = getattr(particle.sub_free_surface, x2y.source)

    # ops
    free_and_sub_free = free_surface | sub_free_surface
    delta_r = remove_normal_component(delta_r, normal_vector, free_and_sub_free)

    # remove splash
    delta_r = delta_r.masked_fill(splash, 0.0)

    return delta_r
