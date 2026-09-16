import torch
import itertools

def num_bucket_and_stride_list(xyz_min, xyz_max, spacing):
    device = xyz_min.device

    # number of buckets
    normalized_bucket_area = (xyz_max - xyz_min)/spacing
    # num_bucket = torch.floor(normalized_bucket_area).long() + 3
    num_bucket = torch.ceil(normalized_bucket_area).long() + 3

    # stride = [1, Nx, Nx*Ny, ...]
    stride = torch.ones_like(num_bucket)
    stride[1:] = num_bucket[:-1]
    stride = torch.cumprod(stride, dim=0)

    # offsets (-1,0,1)^dim
    dim = len(num_bucket)
    offsets = list(itertools.product([-1,0,1], repeat=dim))
    offsets = torch.tensor(offsets, device=device)

    # convert to 1D stride
    stride_list = torch.sum(offsets*stride, dim=1).long()
    return num_bucket, stride_list

def update_bucket(xyz, xyz_min, num_bucket, spacing):
    # bucket index
    normalized_xyz = (xyz - xyz_min[None, :])/spacing
    bucket_indices = torch.floor(normalized_xyz).long() + 1

    # stride
    stride = torch.ones_like(num_bucket)
    stride[1:] = num_bucket[:-1]
    stride = torch.cumprod(stride, dim=0)

    # flatten index
    bucket_indices_flatten = torch.sum(bucket_indices*stride[None,:], dim=1, keepdim=True)
    return bucket_indices_flatten

def count_max_sampling(bucket_index, bucket_stride_list):
    device = bucket_index.device

    unique_bucket_index, count_unique = torch.unique(bucket_index, return_counts=True)

    neighbor_buckets = unique_bucket_index[:, None] + bucket_stride_list[None, :]  # (num_buckets, num_strides)
    neighbor_bucket_values = neighbor_buckets.flatten()

    # count num particle in each neighbor bucket
    neighbor_bucket_pos = torch.searchsorted(unique_bucket_index, neighbor_bucket_values)
    valid_mask = neighbor_bucket_pos < unique_bucket_index.shape[0]
    neighbor_bucket_pos = torch.clamp(neighbor_bucket_pos, max=unique_bucket_index.shape[0] - 1)
    valid_mask = valid_mask & (unique_bucket_index[neighbor_bucket_pos] == neighbor_bucket_values)
    neighbor_counts = torch.zeros_like(neighbor_bucket_values, device=device)
    neighbor_counts[valid_mask] = count_unique[neighbor_bucket_pos[valid_mask]]
    neighbor_counts = neighbor_counts.reshape(neighbor_buckets.shape)

    # cal max num in each bucket and neighbor bucket
    num_particles_in_all_neighbors = neighbor_counts.sum(dim=1)

    return int(num_particles_in_all_neighbors.max().item())
