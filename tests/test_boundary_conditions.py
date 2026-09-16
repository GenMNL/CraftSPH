from types import SimpleNamespace
import pytest
import torch
from craft_sph.boundary.preventing_boundary_penetration import (
    cal_correction,
    cal_distance_from_boundary,
    remove_boundary_normal_velocity,
)
from craft_sph.boundary_conditions_linear_equation import (
    BoundaryConditionsLinearEquation,
)


DTYPE = torch.float64


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_velocity_boundary_conditions_follow_reflection_formulas(spatial_dim, boundary_factory):
    # create boundary velocities
    interpolated = torch.arange(1, spatial_dim**2 + 1, dtype=DTYPE).reshape(spatial_dim, spatial_dim)
    boundary_velocity = torch.linspace(-0.5, 1.0, spatial_dim**2, dtype=DTYPE).reshape(spatial_dim, spatial_dim)
    boundary = boundary_factory(interpolated, spatial_dim)

    # calculate reflected velocities
    expected_non_slip = 2.0 * boundary_velocity - interpolated
    normal = boundary.particle.normal.boundary
    expected_slip = interpolated - 2.0 * torch.sum(
        interpolated * normal, dim=1, keepdim=True
    ) * normal

    torch.testing.assert_close(
        boundary.non_slip("vector_field", boundary_velocity=boundary_velocity), expected_non_slip
    )
    torch.testing.assert_close(boundary.slip("vector_field", "normal"), expected_slip)

    beta = 0.25
    expected_hybrid = beta * expected_slip + (1.0 - beta) * expected_non_slip
    torch.testing.assert_close(
        boundary.slip_and_non_slip_hybrid(
            "vector_field", "normal", beta=beta, boundary_velocity=boundary_velocity
        ),
        expected_hybrid,
    )


def test_neumann_boundary_adds_normal_derivative_over_distance(boundary_factory):
    interpolated = torch.tensor([[1.0], [3.0]], dtype=DTYPE)
    boundary = boundary_factory(interpolated, spatial_dim=2)

    actual = boundary.Neumann("scalar_field", "distance", value=2.5)

    expected = interpolated + 2.5 * boundary.particle.distance.boundary
    torch.testing.assert_close(actual, expected)


def test_dirichlet_source_eliminates_rows_and_columns():
    # create a boundary linear system
    dense = torch.tensor(
        [[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]],
        dtype=DTYPE,
    )
    right_hand_side = torch.tensor([[0.0], [1.0], [2.0]], dtype=DTYPE)
    mask = torch.tensor([[True], [False], [False]])
    boundary = BoundaryConditionsLinearEquation(SimpleNamespace())

    matrix, vector = boundary.Dirichlet_source(
        dense.to_sparse_coo(), right_hand_side, mask, value=2.0
    )

    expected_matrix = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 2.0, -1.0], [0.0, -1.0, 2.0]],
        dtype=DTYPE,
    )
    expected_vector = torch.tensor([[2.0], [3.0], [2.0]], dtype=DTYPE)
    torch.testing.assert_close(matrix.to_dense(), expected_matrix)
    torch.testing.assert_close(vector, expected_vector)


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_penetration_correction_removes_inward_normal_velocity(spatial_dim):
    # create planar boundary particles
    boundary_position = torch.zeros((1, spatial_dim), dtype=DTYPE)
    source_position = boundary_position.clone()
    source_position[:, 0] = 0.02
    particle = SimpleNamespace(
        sim_dim=spatial_dim,
        dtype=DTYPE,
        device=torch.device("cpu"),
        eta=1.0e-12,
        particle_spacing=0.1,
        kernel_radius=0.3,
        num=SimpleNamespace(source=1),
        xyz=SimpleNamespace(boundary=boundary_position, source=source_position),
    )

    # define the boundary normal
    normal_value = torch.zeros((1, spatial_dim), dtype=DTYPE)
    normal_value[:, 0] = 1.0
    normal = SimpleNamespace(boundary=normal_value)

    # build the boundary-to-source relation
    x2y = SimpleNamespace(
        source="boundary",
        target="source",
        indices=torch.tensor([[0]]),
        unique_mask=torch.zeros((1, 1, 1), dtype=torch.bool),
        l2_r_ij=torch.tensor([[[0.02]]], dtype=DTYPE),
    )

    # move particles outside the boundary
    distance, valid, normal_i = cal_distance_from_boundary(particle, x2y, normal, particle.xyz.source)
    correction = cal_correction(particle, x2y, distance, valid, normal_i)
    velocity = torch.linspace(1.5, -0.5, spatial_dim, dtype=DTYPE)[None, :]

    # remove inward normal velocity
    correction, corrected_velocity = remove_boundary_normal_velocity(particle, velocity, correction)

    torch.testing.assert_close(
        correction, 0.07 * normal_value, rtol=1.0e-9, atol=1.0e-10
    )
    expected_velocity = velocity.clone()
    expected_velocity[:, 0] = 0.0
    torch.testing.assert_close(corrected_velocity, expected_velocity)
