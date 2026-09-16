import torch


def _source_indices(base_layout, source_layout, device):
    rows = []
    for key in source_layout:
        _assert_in_layout(key, base_layout)
        start, end = base_layout[key]
        rows.append(torch.arange(start, end, dtype=torch.long, device=device))
    return torch.cat(rows, dim=0)


def _target_index_map(base_layout, target_layout, device):
    index_map = torch.full(
        (_num_particles_in_layout(base_layout),),
        -1,
        dtype=torch.long,
        device=device,
    )
    for key, (target_start, target_end) in target_layout.items():
        _assert_in_layout(key, base_layout)
        base_start, base_end = base_layout[key]
        index_map[base_start:base_end] = torch.arange(target_start, target_end, dtype=torch.long, device=device)
    return index_map


def _object_layout(particle, name):
    offset = 0
    layout = {}
    for key in _object_keys(particle, name):
        num = getattr(particle.num, key)
        layout[key] = (offset, offset + num)
        offset += num
    return layout


def _object_keys(particle, name):
    if name in particle.object_sets:
        return list(particle.object_sets[name])
    if name in particle.object_keys:
        return [name]
    raise ValueError(f"'{name}' is not defined as an object or object_set.")


def _num_particles_in_layout(layout):
    if not layout:
        return 0
    return max(end for _, end in layout.values())


def _assert_in_layout(key, layout):
    if key not in layout:
        raise ValueError(f"'{key}' is not included in the base neighbor.")
