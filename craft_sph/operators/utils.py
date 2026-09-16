import torch


def create_operator_matrix(x2y, operator_weight):
    device = operator_weight.device
    dtype = operator_weight.dtype

    num_source = x2y.num_source
    num_target = x2y.num_target
    _, max_sampling = x2y.indices.shape

    # indices and values for valid neighbors
    valid_mask = ~torch.squeeze(x2y.unique_mask, dim=1)
    row_indices = torch.arange(num_source, device=device)[:, None].expand(-1, max_sampling)[valid_mask]
    col_indices = x2y.indices[valid_mask]
    matrix_values = torch.squeeze(operator_weight, dim=1)[valid_mask]

    # boundary element
    boundary_mask = (col_indices >= num_source)
    boundary_indices = torch.stack([row_indices[boundary_mask],
                                    col_indices[boundary_mask] - num_source])
    boundary_values = matrix_values[boundary_mask]
    A_matrix_boundary_component = torch.sparse_coo_tensor(indices=boundary_indices,
                                                          values=boundary_values,
                                                          size=(num_source, num_target - num_source),
                                                          dtype=dtype, device=device).coalesce()

    # values and indices for source particles (without diagonal values)
    source_mask = (col_indices < num_source)
    source_indices = torch.stack([row_indices[source_mask], col_indices[source_mask]])
    source_values = matrix_values[source_mask]

    # diagonal values for source particles
    diag_indices = torch.arange(num_source, device=device)
    diag_values = torch.zeros((num_source,), dtype=dtype, device=device)
    diag_values.scatter_add_(0, source_indices[0], source_values)
    diag_values = -diag_values
    diag_indices = torch.stack([diag_indices, diag_indices])

    # A_matrix for source particles
    A_matrix = torch.sparse_coo_tensor(indices=torch.cat([source_indices, diag_indices], dim=1),
                                       values=torch.cat([source_values, diag_values]),
                                       size=(num_source, num_source), dtype=dtype, device=device).coalesce()

    A_matrix_boundary = {
        "matrix": A_matrix_boundary_component,
        "source": x2y.source,
        "target": x2y.target,
        "num_source": num_source,
        "num_target": num_target,
    }

    return A_matrix, A_matrix_boundary
