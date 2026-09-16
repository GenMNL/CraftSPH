import torch

def bucket_search(source_bucket, target_bucket, stride_list, max_sampling):
    # info from bucket_info
    device = source_bucket.device
    N_SOURCE = source_bucket.shape[0]
    N_TARGET = target_bucket.shape[0]

    # sort source buckets to get source indices in each bucket
    sorted_source_bucket, source_sort_idx = torch.sort(source_bucket, dim=0)
    source_bucket_list, source_num_points_each_bucket = torch.unique_consecutive(sorted_source_bucket, return_counts=True)
    source_bucket_list = source_bucket_list.reshape(-1)

    # sort target buckets to get target indices in each bucket
    sorted_target_bucket, target_sort_idx = torch.sort(target_bucket, dim=0)
    target_bucket_list, target_num_points_each_bucket = torch.unique_consecutive(sorted_target_bucket, return_counts=True)
    target_bucket_list = target_bucket_list.reshape(-1)
    target_unique_cumsum = torch.concat([torch.tensor([0], device=device),
                                         torch.cumsum(target_num_points_each_bucket, dim=0)])

    # neighbor search for each bucket
    fill_value = max(N_TARGET, N_SOURCE)
    if target_bucket_list.shape[0] == 0:
        neighbor_candidate_indices = torch.full((N_SOURCE, max_sampling), fill_value=0, dtype=torch.int64, device=device)
        unique_mask = torch.ones((N_SOURCE, 1, max_sampling), dtype=torch.bool, device=device)
        return neighbor_candidate_indices, unique_mask

    num_source_buckets = source_bucket_list.shape[0]
    num_strides = stride_list.shape[0]

    # find all source-bucket to target-bucket pairs at once
    neighbor_buckets = source_bucket_list[:, None] + stride_list[None, :]
    neighbor_bucket_values = neighbor_buckets.flatten()
    neighbor_bucket_pos = torch.searchsorted(target_bucket_list, neighbor_bucket_values)
    valid_mask = neighbor_bucket_pos < target_bucket_list.shape[0]
    neighbor_bucket_pos = torch.clamp(neighbor_bucket_pos, max=target_bucket_list.shape[0] - 1)
    valid_mask = valid_mask & (target_bucket_list[neighbor_bucket_pos] == neighbor_bucket_values)

    # count and place target candidates for each source bucket
    candidate_counts = torch.zeros_like(neighbor_bucket_values)
    candidate_counts[valid_mask] = target_num_points_each_bucket[neighbor_bucket_pos[valid_mask]]
    candidate_counts_2d = candidate_counts.reshape(num_source_buckets, num_strides)
    candidate_col_start = torch.cumsum(candidate_counts_2d, dim=1) - candidate_counts_2d
    candidate_col_start = candidate_col_start.flatten()

    # expand valid bucket pairs to target candidate indices
    valid_pair_indices = torch.nonzero(candidate_counts > 0, as_tuple=False).flatten()
    valid_candidate_counts = candidate_counts[valid_pair_indices]
    repeated_pair_indices = torch.repeat_interleave(valid_pair_indices, valid_candidate_counts)
    repeated_pair_start = torch.repeat_interleave(torch.cumsum(valid_candidate_counts, dim=0) - valid_candidate_counts, valid_candidate_counts)
    local_candidate_indices = torch.arange(repeated_pair_indices.shape[0], device=device) - repeated_pair_start

    # cal row and column indices in the bucket candidate table
    bucket_row = repeated_pair_indices//num_strides
    target_start = target_unique_cumsum[neighbor_bucket_pos[repeated_pair_indices]]
    candidate_indices = target_sort_idx[target_start + local_candidate_indices, 0]
    bucket_col = candidate_col_start[repeated_pair_indices] + local_candidate_indices

    # create candidate indices for each source bucket
    bucket_candidate_indices = torch.full((num_source_buckets, max_sampling), fill_value=fill_value, dtype=torch.int64, device=device)
    bucket_candidate_indices[bucket_row, bucket_col] = candidate_indices

    # copy bucket candidates to each source particle in that bucket
    source_bucket_id = torch.empty((N_SOURCE,), dtype=torch.long, device=device)
    source_bucket_id[source_sort_idx[:, 0]] = torch.repeat_interleave(torch.arange(num_source_buckets, device=device), source_num_points_each_bucket)
    neighbor_candidate_indices = bucket_candidate_indices[source_bucket_id]

    # create mask to replace myself to 0
    mask = neighbor_candidate_indices == fill_value
    neighbor_candidate_indices[mask] = int(0)
    unique_mask = torch.unsqueeze(mask, dim=1)

    return neighbor_candidate_indices, unique_mask
