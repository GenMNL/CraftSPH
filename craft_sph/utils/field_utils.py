import torch


def make_field_mask(particle, obj_key, mask_keys, like):
    mask = torch.zeros_like(like, dtype=torch.bool)
    for mask_key in mask_keys:
        mask_value = getattr(getattr(particle, mask_key), obj_key)
        mask = mask | mask_value.expand_as(like)
    return mask


def shift_field_to_reference(particle, x2y, phi:str, target_value:float, reference_mask_keys:list=None, reference_obj:str=None):
    phi = getattr(particle, phi)

    # phi reference
    if reference_obj is None:
        reference_obj = x2y.source
    phi_reference = getattr(phi, reference_obj)

    # mask
    if reference_mask_keys is not None:
        mask = make_field_mask(particle, reference_obj, reference_mask_keys, phi_reference)
        phi_reference = phi_reference[mask]
    assert phi_reference.numel() > 0, "reference field must not be empty."

    # shift field
    phi_old = getattr(phi, x2y.source)
    error = target_value - phi_reference
    shift = torch.mean(error)
    return phi_old + shift
