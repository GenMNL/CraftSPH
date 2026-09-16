import torch


def boundary_diag(A_matrix_boundary_component):
    dtype = A_matrix_boundary_component.dtype
    device = A_matrix_boundary_component.device

    A_matrix_boundary_component = A_matrix_boundary_component.coalesce()
    num_source = A_matrix_boundary_component.shape[0]
    row, _ = A_matrix_boundary_component.indices()
    values = A_matrix_boundary_component.values()

    # diag indices
    diag_indices = torch.arange(num_source, dtype=torch.long, device=device)
    diag_values = torch.zeros((num_source,), dtype=dtype, device=device)
    diag_values.scatter_add_(0, row, values)
    diag_values = -diag_values
    diag_indices = torch.stack([diag_indices, diag_indices])

    # create sparse tensor
    out = torch.sparse_coo_tensor(indices=diag_indices, values=diag_values,
                                  size=(num_source, num_source),
                                  dtype=dtype, device=device).coalesce()
    return out


def boundary_interpolation_matrix(A_matrix_boundary_component, interpolation_weight, x2y, num_solution):
    # assert for input
    assert A_matrix_boundary_component.shape[1] == x2y.num_source
    assert num_solution == x2y.num_target

    dtype = A_matrix_boundary_component.dtype
    device = A_matrix_boundary_component.device

    # indices and values of A_matrix_boundary_component
    A_matrix_boundary_component = A_matrix_boundary_component.coalesce()
    boundary_row, boundary_col = A_matrix_boundary_component.indices()
    boundary_value = A_matrix_boundary_component.values()

    # create new A_matrix
    col_indices = x2y.indices[boundary_col]
    valid_mask = (col_indices < num_solution) & ~torch.squeeze(x2y.unique_mask[boundary_col], dim=1)
    valid_pair_indices = torch.nonzero(valid_mask, as_tuple=False)

    # Gather only valid boundary-neighbor pairs to avoid materializing interpolation_weight[boundary_col].
    boundary_entries = valid_pair_indices[:, 0]
    neighbor_slots = valid_pair_indices[:, 1]
    boundary_col = boundary_col[boundary_entries]
    row_indices = boundary_row[boundary_entries]
    col_indices = x2y.indices[boundary_col, neighbor_slots]

    # Build COO values directly from the paired boundary coefficient and interpolation weight.
    boundary_coefficients = boundary_value[boundary_entries]
    interpolation_coefficients = interpolation_weight[boundary_col, neighbor_slots]
    values = boundary_coefficients*interpolation_coefficients
    indices = torch.stack([row_indices, col_indices])
    del col_indices, valid_mask, valid_pair_indices, boundary_entries, neighbor_slots, row_indices, boundary_row, boundary_col, boundary_value, boundary_coefficients, interpolation_coefficients

    # create sparse tensor
    out = torch.sparse_coo_tensor(indices=indices, values=values,
                                  size=(num_solution, num_solution),
                                  dtype=dtype, device=device).coalesce()
    return out


def select_boundary_matrix(A_matrix_boundary, particle, key):
    A_matrix_boundary_component = A_matrix_boundary["matrix"].coalesce()
    row, col = A_matrix_boundary_component.indices()
    values = A_matrix_boundary_component.values()

    target = A_matrix_boundary["target"]
    num_source = A_matrix_boundary["num_source"]
    object_keys = particle.object_sets[target] if target in particle.object_sets else [target]
    selected_keys = set(particle.object_sets[key]) if key in particle.object_sets else {key}

    offset = 0
    selected_ranges = []
    selected_width = 0
    for object_key in object_keys:
        num = getattr(particle.num, object_key)
        next_offset = offset + num
        if object_key in selected_keys:
            start = max(offset, num_source) - num_source
            end = max(next_offset, num_source) - num_source
            width = end - start
            if width > 0:
                selected_ranges.append((start, end, selected_width))
                selected_width += width
        offset = next_offset

    if not selected_ranges:
        raise ValueError(f"{key} is not included in {target}.")

    selected_rows = []
    selected_cols = []
    selected_values = []
    for start, end, new_start in selected_ranges:
        mask = (col >= start) & (col < end)
        selected_rows.append(row[mask])
        selected_cols.append(col[mask] - start + new_start)
        selected_values.append(values[mask])

    selected_row = torch.cat(selected_rows, dim=0)
    selected_col = torch.cat(selected_cols, dim=0)
    selected_value = torch.cat(selected_values, dim=0)
    indices = torch.stack([selected_row, selected_col])

    out = torch.sparse_coo_tensor(indices=indices, values=selected_value,
                                  size=(A_matrix_boundary_component.shape[0], selected_width),
                                  dtype=A_matrix_boundary_component.dtype,
                                  device=A_matrix_boundary_component.device).coalesce()
    return out


def column_value(value, num, dtype, device):
    if torch.is_tensor(value):
        value = value.to(dtype=dtype, device=device)
        return value.reshape(num, -1)

    return torch.full((num, 1), fill_value=value, dtype=dtype, device=device)
