import torch


def surface_fitting_shifting(function_and_operator, inner2outer, outer2inner):
    particle = function_and_operator.particle
    x2y = function_and_operator.x2y

    signed_distance = getattr(particle.surface_signed_distance, x2y.source)
    normal_vector = getattr(particle.normal_vector, x2y.source)
    free_surface = getattr(particle.free_surface, x2y.source)
    sub_splash = getattr(particle.sub_splash, x2y.source)

    direction_mask = torch.zeros_like(signed_distance, dtype=torch.bool)
    if inner2outer:
        direction_mask = direction_mask | (signed_distance < 0.0)
    if outer2inner:
        direction_mask = direction_mask | (signed_distance > 0.0)

    shift_mask = (free_surface | sub_splash) & direction_mask
    delta_r_suf = -signed_distance*normal_vector
    return delta_r_suf.masked_fill(~shift_mask, 0.0)
