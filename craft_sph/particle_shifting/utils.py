import torch

def shift_limit(delta_r, d_x, eta, shift_limit):
    abs_delta_r = torch.sqrt(torch.sum(delta_r**2, dim=1, keepdim=True))
    scale = torch.clamp(shift_limit*d_x/(abs_delta_r + eta), max=1.0)
    return delta_r*scale


def remove_normal_component(delta_r, normal_vector, mask):
    delta_r_normal = torch.sum(normal_vector*delta_r, dim=1, keepdim=True)
    delta_r_normal = delta_r_normal*normal_vector
    return torch.where(mask, delta_r - delta_r_normal, delta_r)


def remove_splash_and_sub_splash_shift(particle, x2y, phi, shift_splash, shift_sub_splash):
    if shift_splash == True and shift_sub_splash == True:
        return phi

    stop_shift = torch.zeros_like(phi[:, :1], dtype=torch.bool)
    if shift_splash == False:
        splash = getattr(particle.splash, x2y.source)
        stop_shift = stop_shift | splash

    if shift_sub_splash == False:
        sub_splash = getattr(particle.sub_splash, x2y.source)
        stop_shift = stop_shift | sub_splash

    return phi.masked_fill(stop_shift, 0.0)


def advect_fields_by_shift(particle, operator, delta_r, field_keys:list, key_obj:str):
    for key in field_keys:
        field = getattr(particle, key)
        jac_field = operator.jacobian(key)
        delta_field = torch.sum(jac_field*delta_r[:, None, :], dim=2)

        field_current = getattr(field, key_obj)
        setattr(field, key_obj, field_current + delta_field)
