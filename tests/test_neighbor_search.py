from types import SimpleNamespace
import pytest
import torch
from craft_sph.neighbor_search import NeighborSearch
from craft_sph.neighbors.update_bucket import (
    count_max_sampling,
    num_bucket_and_stride_list,
    update_bucket,
)
from craft_sph.neighbors.bucket_search import bucket_search
from craft_sph.utils.variable import _Variable


class CompositeParticle:
    def __init__(self, spatial_dim):
        # define source and target sets
        self.object_keys = ["a", "b", "c", "d"]
        self.object_sets = {
            "_all": self.object_keys,
            "all": self.object_keys,
            "ab": ["a", "b"],
            "ba": ["b", "a"],
            "bc": ["b", "c"],
            "cd": ["c", "d"],
        }
        self.bucket_spacing = 1.0
        self.num = _Variable(self.object_sets)
        self.xyz = _Variable(self.object_sets)
        self.identity = _Variable(self.object_sets)
        self.selected = _Variable(self.object_sets)
        self.bucket_indices = _Variable(self.object_sets)
        self.neighbor = _Variable(self.object_sets)

        # create particle positions
        xyz = torch.tensor(
            [
                [0.1, 0.1, 0.1],
                [2.2, 0.2, 1.2],
                [0.2, 0.2, 0.2],
                [1.2, 0.1, 1.1],
                [3.1, 0.2, 0.3],
                [2.1, 1.1, 1.3],
                [0.1, 2.2, 0.4],
                [3.2, 2.1, 1.4],
            ],
            dtype=torch.float64,
        )[:, :spatial_dim]

        for object_index, key in enumerate(self.object_keys):
            start = 2 * object_index
            end = start + 2
            setattr(self.num, key, 2)
            setattr(self.xyz, key, xyz[start:end])
            identity = torch.arange(start, end, dtype=torch.long)[:, None]
            setattr(self.identity, key, identity)
            setattr(self.selected, key, identity.remainder(2).bool())

    def add_variable(self, obj, name):
        setattr(obj, name, _Variable(self.object_sets))


SET_RELATION_CASES = [
    pytest.param("a", "a", id="same-atomic"),
    pytest.param("a", "c", id="disjoint-atomic"),
    pytest.param("a", "ab", id="target-contains-source"),
    pytest.param("ab", "a", id="source-contains-target"),
    pytest.param("ab", "ab", id="same-composite"),
    pytest.param("ab", "ba", id="same-members-reordered"),
    pytest.param("ab", "bc", id="partially-overlapping-composites"),
    pytest.param("ab", "cd", id="disjoint-composites"),
]


def assert_neighbor_matches_bucket_adjacency(particle, source, target, neighbor):
    bucket = particle.bucket_indices.base
    source_bucket = getattr(bucket, source)[:, 0]
    target_bucket = getattr(bucket, target)[:, 0]
    stride_values = set(bucket._metadata["stride_list"].tolist())
    source_identity = getattr(particle.identity, source)[:, 0]
    target_identity = getattr(particle.identity, target)[:, 0]
    source_xyz = getattr(particle.xyz, source)
    target_xyz = getattr(particle.xyz, target)

    assert neighbor.num_source == source_xyz.shape[0]
    assert neighbor.num_target == target_xyz.shape[0]
    for row, source_bucket_index in enumerate(source_bucket.tolist()):
        # verify neighbor indices
        valid_slots = torch.nonzero(~neighbor.unique_mask[row, 0], as_tuple=False).flatten()
        actual = neighbor.indices[row, valid_slots].tolist()
        expected = [
            target_index
            for target_index, target_bucket_index in enumerate(target_bucket.tolist())
            if target_bucket_index - source_bucket_index in stride_values
        ]
        assert sorted(actual) == sorted(expected)
        assert len(actual) == len(set(actual))

        # verify relative positions
        for slot in valid_slots:
            target_index = int(neighbor.indices[row, slot])
            expected_displacement = target_xyz[target_index] - source_xyz[row]
            torch.testing.assert_close(neighbor.r_ij[row, :, slot], expected_displacement)
            torch.testing.assert_close(
                neighbor.l2_r_ij[row, 0, slot],
                torch.linalg.vector_norm(expected_displacement),
            )

        # verify the self neighbor
        matching_target = torch.nonzero(target_identity == source_identity[row], as_tuple=False).flatten()
        self_occurrences = sum(
            target_identity[target_index] == source_identity[row]
            for target_index in actual
        )
        assert int(self_occurrences) == matching_target.numel()
        if matching_target.numel() == 1:
            self_slot = valid_slots[neighbor.indices[row, valid_slots] == matching_target.item()]
            assert self_slot.numel() == 1
            torch.testing.assert_close(
                neighbor.r_ij[row, :, self_slot.item()],
                torch.zeros_like(source_xyz[row]),
            )


def test_bucket_indices_match_manual_flattening():
    xyz_min = torch.tensor([0.0, 0.0])
    xyz_max = torch.tensor([3.0, 2.0])
    num_bucket, strides = num_bucket_and_stride_list(xyz_min, xyz_max, spacing=1.0)

    xyz = torch.tensor([[0.2, 0.3], [1.2, 0.3], [0.2, 1.3]])
    indices = update_bucket(xyz, xyz_min, num_bucket, spacing=1.0)

    assert num_bucket.tolist() == [6, 5]
    assert set(strides.tolist()) == {-7, -6, -5, -1, 0, 1, 5, 6, 7}
    assert indices[:, 0].tolist() == [7, 8, 13]


@pytest.mark.parametrize("spatial_dim", [2, 3])
@pytest.mark.parametrize(("source", "target"), SET_RELATION_CASES)
def test_neighbor_search_covers_all_set_relationships(spatial_dim, source, target):
    particle = CompositeParticle(spatial_dim)

    # run the source-to-target search
    NeighborSearch.update_bucket(particle)
    NeighborSearch.update_neighbor(particle, source=source, target=target)

    neighbor = getattr(particle.neighbor, f"{source}2{target}")
    assert_neighbor_matches_bucket_adjacency(particle, source, target, neighbor)


@pytest.mark.parametrize("spatial_dim", [2, 3])
@pytest.mark.parametrize(("source", "target"), SET_RELATION_CASES)
def test_neighbor_subset_extraction_covers_all_set_relationships(spatial_dim, source, target):
    particle = CompositeParticle(spatial_dim)

    # search the complete particle sets
    NeighborSearch.update_bucket(particle)
    NeighborSearch.update_neighbor(particle, source="all", target="all")
    # extract the requested subset
    NeighborSearch.extract_neighbor_subset(particle, "all2all", source=source, target=target)

    neighbor = getattr(particle.neighbor, f"{source}2{target}")
    assert_neighbor_matches_bucket_adjacency(particle, source, target, neighbor)


@pytest.mark.parametrize("spatial_dim", [2, 3])
@pytest.mark.parametrize(("source", "target"), SET_RELATION_CASES)
def test_neighbor_target_exclusion_covers_all_set_relationships(spatial_dim, source, target):
    particle = CompositeParticle(spatial_dim)

    # search the original particle sets
    NeighborSearch.update_bucket(particle)
    NeighborSearch.update_neighbor(particle, source=source, target=target)
    neighbor = getattr(particle.neighbor, f"{source}2{target}")
    original_mask = neighbor.unique_mask.clone()

    # exclude the selected targets
    NeighborSearch.exclude_target_from_neighbor(particle, f"{source}2{target}", "selected")

    excluded = getattr(particle.neighbor, f"{source}2{target}_without_selected")
    selected_target = getattr(particle.selected, target)
    expected_mask = original_mask | selected_target[neighbor.indices].permute(0, 2, 1)
    torch.testing.assert_close(excluded.unique_mask, expected_mask)
    torch.testing.assert_close(neighbor.unique_mask, original_mask)
    torch.testing.assert_close(excluded.indices, neighbor.indices)
    torch.testing.assert_close(excluded.r_ij, neighbor.r_ij)
    torch.testing.assert_close(excluded.l2_r_ij, neighbor.l2_r_ij)


def test_neighbor_argument_pair_must_be_complete():
    particle = CompositeParticle(2)

    for key, spacing in (("fine", None), (None, 0.5)):
        with pytest.raises(ValueError):
            NeighborSearch.update_bucket(particle, key=key, spacing=spacing)


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_bucket_search_matches_brute_force_bucket_adjacency(spatial_dim):
    # create random particle positions
    generator = torch.Generator().manual_seed(1234 + spatial_dim)
    source_xyz = 4.0 * torch.rand((23, spatial_dim), generator=generator)
    target_xyz = 4.0 * torch.rand((31, spatial_dim), generator=generator)

    # create bucket indices
    xyz_min = torch.minimum(source_xyz.min(dim=0).values, target_xyz.min(dim=0).values)
    xyz_max = torch.maximum(source_xyz.max(dim=0).values, target_xyz.max(dim=0).values)
    num_bucket, strides = num_bucket_and_stride_list(xyz_min, xyz_max, spacing=0.75)
    source_bucket = update_bucket(source_xyz, xyz_min, num_bucket, spacing=0.75)
    target_bucket = update_bucket(target_xyz, xyz_min, num_bucket, spacing=0.75)

    # search neighboring buckets
    max_sampling = count_max_sampling(torch.cat([source_bucket, target_bucket], dim=0), strides)
    indices, mask = bucket_search(source_bucket, target_bucket, strides, max_sampling)

    # compare with brute-force neighbors
    stride_values = set(strides.tolist())
    for row, source_value in enumerate(source_bucket[:, 0].tolist()):
        actual = set(indices[row, ~mask[row, 0]].tolist())
        expected = {
            target_index
            for target_index, target_value in enumerate(target_bucket[:, 0].tolist())
            if target_value - source_value in stride_values
        }
        assert actual == expected
