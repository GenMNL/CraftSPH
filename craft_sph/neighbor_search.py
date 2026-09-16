import torch
from .neighbors.update_bucket import update_bucket, num_bucket_and_stride_list, count_max_sampling
from .neighbors.bucket_search import bucket_search
from .neighbors.extract_neighbor_subset import _object_layout, _source_indices, _target_index_map, _num_particles_in_layout

class NeighborSearch():

    @staticmethod
    def update_bucket(particle, key:str=None, spacing:float=None):
        if (key is None) != (spacing is None):
            raise ValueError(f"Invalid arguments: key={key}, spacing={spacing}")

        if key is None:
            key = "base"
            spacing = particle.bucket_spacing

        # create bucket object
        particle.add_variable(particle.bucket_indices, key)
        obj = getattr(particle.bucket_indices, key)

        # cal min and max of all xyz
        xyz_all = []
        for obj_key in particle.object_keys:
            xyz = getattr(particle.xyz, obj_key)
            xyz_all.append(xyz)
        xyz_all = torch.cat(xyz_all, dim=0)
        xyz_min = torch.min(xyz_all, dim=0)[0]
        xyz_max = torch.max(xyz_all, dim=0)[0]

        # cal num_bucket and stride_list
        num_bucket, stride_list = num_bucket_and_stride_list(xyz_min, xyz_max, spacing)

        # cal indices
        for obj_key in particle.object_keys:
            xyz = getattr(particle.xyz, obj_key)
            bucket_indices = update_bucket(xyz, xyz_min, num_bucket, spacing)
            setattr(obj, obj_key, bucket_indices)

        # count max sampling
        max_sampling = count_max_sampling(obj._all, stride_list)

        # save metadata
        obj._metadata = {
            "spacing": spacing,
            "stride_list": stride_list,
            "max_sampling": max_sampling
        }

    @staticmethod
    def update_neighbor(particle, source, target, bucket_indices_key=None):
        # get bucket_indices
        if bucket_indices_key is None:
            bucket_idx = particle.bucket_indices.base
        else:
            bucket_idx = getattr(particle.bucket_indices, bucket_indices_key)

        # create neighbor object
        key = f"{source}2{target}"
        particle.add_variable(particle.neighbor, key)
        obj = getattr(particle.neighbor, key)
        obj.source = source
        obj.target = target

        # get xyz
        xyz_i = getattr(particle.xyz, source)
        xyz_j = getattr(particle.xyz, target)
        obj.num_source, _ = xyz_i.shape
        obj.num_target, _ = xyz_j.shape

        # get index
        source_index = getattr(bucket_idx, source)
        target_index = getattr(bucket_idx, target)

        # neighbor search
        obj.indices, obj.unique_mask = bucket_search(
            source_bucket=source_index,
            target_bucket=target_index,
            stride_list=bucket_idx._metadata["stride_list"],
            max_sampling=bucket_idx._metadata["max_sampling"]
        )

        # cal relative distance and l2 distance
        xyz_j = xyz_j[obj.indices].permute(0, 2, 1)
        obj.r_ij = xyz_j - xyz_i[..., None]
        obj.l2_r_ij = torch.sqrt(torch.sum(obj.r_ij**2, dim=1, keepdim=True))

    @staticmethod
    def extract_neighbor_subset(particle, x2y:str, source:str, target:str):
        base_x2y = getattr(particle.neighbor, x2y)
        device = base_x2y.indices.device
        base_source_layout = _object_layout(particle, base_x2y.source)
        source_layout = _object_layout(particle, source)
        base_target_layout = _object_layout(particle, base_x2y.target)
        target_layout = _object_layout(particle, target)

        source_indices = _source_indices(base_source_layout, source_layout, device)
        target_map = _target_index_map(base_target_layout, target_layout, device)

        # create neighbor object
        key = f"{source}2{target}"
        particle.add_variable(particle.neighbor, key)
        obj = getattr(particle.neighbor, key)
        obj.source = source
        obj.target = target

        mapped_indices = target_map[base_x2y.indices[source_indices]]
        valid_mask = mapped_indices >= 0

        # save neighbor object
        obj.num_source = _num_particles_in_layout(source_layout)
        obj.num_target = _num_particles_in_layout(target_layout)
        obj.indices = mapped_indices.clamp(min=0)
        obj.unique_mask = base_x2y.unique_mask[source_indices] | ~valid_mask[:, None, :]
        obj.r_ij = base_x2y.r_ij[source_indices]
        obj.l2_r_ij = base_x2y.l2_r_ij[source_indices]

    @staticmethod
    def exclude_target_from_neighbor(particle, x2y:str, key:str):
        # load base x2y
        base_x2y = getattr(particle.neighbor, x2y)
        new_key = f"{base_x2y.source}2{base_x2y.target}_without_{key}"
        particle.add_variable(particle.neighbor, new_key)
        obj = getattr(particle.neighbor, new_key)
        obj.source = base_x2y.source
        obj.target = base_x2y.target

        # remove target from neighbor
        target_mask = getattr(getattr(particle, key), base_x2y.target)
        target_mask = target_mask[base_x2y.indices].permute(0, 2, 1)

        # save excluded neighbor object
        obj.num_source = base_x2y.num_source
        obj.num_target = base_x2y.num_target
        obj.indices = base_x2y.indices
        obj.unique_mask = base_x2y.unique_mask | target_mask
        obj.r_ij = base_x2y.r_ij
        obj.l2_r_ij = base_x2y.l2_r_ij
