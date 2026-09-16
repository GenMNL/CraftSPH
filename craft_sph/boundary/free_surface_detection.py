import torch
import numpy as np
from types import SimpleNamespace


def moment_matrix(function_and_operator, neighbor_mask=None, eigen=False, det=False, keep_matrix=True):
    particle = function_and_operator.particle
    x2y = function_and_operator.x2y

    # tentative x2y
    if neighbor_mask is None:
        unique_mask_for_moment = x2y.unique_mask
    else:
        neighbor_mask = torch.squeeze(neighbor_mask, dim=1) if neighbor_mask.ndim == 3 else neighbor_mask
        unique_mask_for_moment = x2y.unique_mask | torch.logical_not(neighbor_mask[:, None, :])
    x2y_for_moment = SimpleNamespace(l2_r_ij=x2y.l2_r_ij, unique_mask=unique_mask_for_moment)

    # cal weight
    weight = torch.squeeze(function_and_operator.cal_W_ij(x2y_for_moment), dim=1)

    # create basis for moment matrix
    num_source, _, max_sampling = x2y.r_ij.shape
    ones = torch.ones((num_source, 1, max_sampling), dtype=particle.dtype, device=particle.device)
    basis = torch.cat([ones, x2y.r_ij/particle.particle_spacing], dim=1)

    # create moment matrix
    M = torch.einsum('nr,nir,njr->nij', weight, basis, basis)

    result = {"weight": weight}
    if keep_matrix:
        result["matrix"] = M
        result["basis"] = basis
    if eigen:
        result["eigenvalues"], result["eigenvectors"] = torch.linalg.eigh(M)
    if det:
        result["determinant"] = torch.linalg.det(M)
    return result


def surface_fitting(function_and_operator, normal_vector):
    particle = function_and_operator.particle
    x2y = function_and_operator.x2y
    free_surface = getattr(particle.free_surface, x2y.source)

    free_surface_j = getattr(particle.free_surface, x2y.target)[x2y.indices].permute(0, 2, 1)
    moment = moment_matrix(function_and_operator, neighbor_mask=free_surface_j, eigen=True, keep_matrix=False)
    weight = moment["weight"]
    eigenvectors = moment["eigenvectors"]
    del moment

    neighbor_count = torch.sum(weight > 0, dim=1, keepdim=True)
    valid_mask = free_surface & (neighbor_count >= particle.sim_dim)

    # cal eigen vector
    coefficients = eigenvectors[:, :, 0]
    fitted_normal = coefficients[:, 1:]

    # cal new normal vector
    abs_fitted_normal = torch.sqrt(torch.sum(fitted_normal**2, dim=1, keepdim=True))
    valid_mask = valid_mask & (abs_fitted_normal > particle.eta)
    fitted_normal = fitted_normal/(abs_fitted_normal + particle.eta)

    # fix direction of new normal vector
    dot_normal = torch.sum(fitted_normal*normal_vector, dim=1, keepdim=True)
    signed_distance = coefficients[:, :1]*particle.particle_spacing/(abs_fitted_normal + particle.eta)

    flip_direction = dot_normal < 0

    fitted_normal = torch.where(flip_direction, -fitted_normal, fitted_normal)
    signed_distance = torch.where(flip_direction, -signed_distance, signed_distance)
    signed_distance = torch.where(valid_mask, signed_distance, 0.0)
    normal_vector = torch.where(valid_mask & free_surface, fitted_normal, normal_vector)

    # 5th step: determine sub-splash particle
    sub_splash = valid_mask & free_surface & (signed_distance >= 0.5*particle.particle_spacing)

    setattr(particle.normal_vector, x2y.source, normal_vector)
    setattr(particle.sub_splash, x2y.source, sub_splash)
    setattr(particle.surface_signed_distance, x2y.source, signed_distance)


def detect_free_surface_masks(function_and_operator, particle, x2y, rho_SPH, rho_initial, bias_vector, normal_vector):
    # 1st step: classification and splash particle detection
    abs_bias_vector = torch.sqrt(torch.sum(bias_vector**2, dim=1, keepdim=True))

    splash_1 = rho_SPH < 0.4*rho_initial

    free_surface_candidate_1 = (0.4*rho_initial <= rho_SPH) & (rho_SPH <= 0.9*0.9*rho_initial)

    gs_candidate_1 = (0.9*0.9*rho_initial < rho_SPH) & (rho_SPH < 0.9*rho_initial)
    gs_candidate_2 = (0.9*rho_initial <= rho_SPH) & (0.1 < abs_bias_vector)
    gs_candidate = gs_candidate_1 | gs_candidate_2

    inter_candidate_1 = (0.9*rho_initial <= rho_SPH) & (abs_bias_vector <= 0.1)

    # 2nd step: geometric_scan
    H = 0.5*particle.bucket_spacing

    r_ij_jT = x2y.r_ij - H*normal_vector[:, :, None]
    l2_r_ij_jT = torch.sqrt(torch.sum(r_ij_jT**2, dim=1, keepdim=True)) # (N, 1, N)

    tmp = normal_vector[:, :, None]*x2y.r_ij # (N, C, max_sampling)
    tmp = torch.sum(tmp, dim=1, keepdim=True)/x2y.l2_r_ij # (N, 1, max_sampling)
    # Equivalent to arccos(tmp) <= pi/4, with tmp > 1 kept False as in the original formula.
    area_A = (x2y.l2_r_ij <= np.sqrt(2)*H) & (tmp <= 1.0) & (tmp >= np.cos(np.pi/4))
    area_B = (x2y.l2_r_ij > np.sqrt(2)*H) & (l2_r_ij_jT <= H)
    geometric_scan = torch.any((area_A | area_B), dim=2)

    inter_candidate_2 = gs_candidate & geometric_scan
    free_surface_candidate_2 = gs_candidate & torch.logical_not(geometric_scan)

    inter_candidate_1_2 = inter_candidate_1 | inter_candidate_2
    free_surface_candidate_1_2 = free_surface_candidate_1 | free_surface_candidate_2

    # 3rd step: free surface and splash particle detection
    particle.add_variable(particle, "_tmp", order=0, dtype="bool")
    setattr(particle._tmp, x2y.source, inter_candidate_1_2)
    inter_candidate_j = getattr(particle._tmp, x2y.target)[x2y.indices].permute(0, 2, 1)
    l2_inter_candidate = x2y.l2_r_ij.masked_fill(x2y.unique_mask | torch.logical_not(inter_candidate_j), 100*H)

    nearest_neighbor_l2 = torch.min(l2_inter_candidate, dim=2)[0]
    del l2_inter_candidate

    free_surface_1 = (nearest_neighbor_l2 >= 1.5*particle.particle_spacing) & inter_candidate_1_2
    free_surface_2 = (nearest_neighbor_l2 < 2.5*particle.particle_spacing) & free_surface_candidate_1_2
    splash_2 = (nearest_neighbor_l2 >= 2.5*particle.particle_spacing) & free_surface_candidate_1_2

    splash = splash_1 | splash_2
    free_surface = free_surface_1 | free_surface_2

    splash_free_surface = splash | free_surface
    inter = torch.logical_not(splash_free_surface)

    # Restore missed free-surface particles near already detected free surface.
    setattr(particle._tmp, x2y.target, torch.zeros_like(getattr(particle._tmp, x2y.target)))
    setattr(particle._tmp, x2y.source, splash)
    splash_j = getattr(particle._tmp, x2y.target)[x2y.indices].permute(0, 2, 1)
    not_splash_neighbor = torch.logical_not(splash_j)

    # cal moment matrix
    moment = moment_matrix(function_and_operator, neighbor_mask=not_splash_neighbor, eigen=True, keep_matrix=False)
    eigenvalues = moment["eigenvalues"]
    del moment
    lambda_min = eigenvalues[:, :1]
    lambda_sum = torch.sum(eigenvalues, dim=1, keepdim=True)
    lambda_min_ratio = lambda_min/(lambda_sum + particle.eta)
    weak_support = lambda_min_ratio < 0.12

    setattr(particle._tmp, x2y.source, free_surface)
    free_surface_j = getattr(particle._tmp, x2y.target)[x2y.indices].permute(0, 2, 1)
    near_free_surface = torch.any(torch.logical_not(x2y.unique_mask) & free_surface_j, dim=2)

    # renew free surface and inter
    restore_free_surface = inter & weak_support & near_free_surface
    free_surface = free_surface | restore_free_surface
    inter = inter & torch.logical_not(restore_free_surface)

    # 4th step: sub-free surface particle detection
    # Map updated source free-surface flags to target-neighbor indices.
    setattr(particle._tmp, x2y.target, torch.zeros_like(getattr(particle._tmp, x2y.target)))
    setattr(particle._tmp, x2y.source, free_surface)
    free_surface_j = getattr(particle._tmp, x2y.target)[x2y.indices].permute(0, 2, 1)
    mask_non_free_surface_neighbor = torch.logical_not(free_surface_j) # True: inter, False: free and sub-free

    # remove non-free_surface particle for l2_without_unique
    l2_free_surface = x2y.l2_r_ij.masked_fill(x2y.unique_mask | mask_non_free_surface_neighbor, 100*H)
    nearest_neighbor_l2_with_free_surface = torch.min(l2_free_surface, dim=2)[0]
    del l2_free_surface

    kernel_radius = particle.kernel_radius
    sub_free_surface = (nearest_neighbor_l2_with_free_surface < kernel_radius) & inter

    # save
    setattr(particle.inter, x2y.source, inter)
    setattr(particle.splash, x2y.source, splash)
    setattr(particle.free_surface, x2y.source, free_surface)
    setattr(particle.sub_free_surface, x2y.source, sub_free_surface)
