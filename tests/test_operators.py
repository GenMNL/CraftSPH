import math
from types import SimpleNamespace
import pytest
import torch
from craft_sph.operators.lssph import LSSPH
from craft_sph.boundary.linear_equation import boundary_diag
from tests.cases import OPERATORS


def scalar_field(xyz):
    result = torch.zeros_like(xyz[:, 0:1])
    for dim in range(xyz.shape[1]):
        coefficient = 1.0 / (dim + 1)
        coordinate = xyz[:, dim : dim + 1]
        if dim % 2 == 0:
            result = result + coefficient * torch.sin(2.0 * math.pi * coordinate)
        else:
            result = result + coefficient * torch.cos(2.0 * math.pi * coordinate)
    return result


def scalar_gradient(xyz):
    derivatives = []
    for dim in range(xyz.shape[1]):
        coefficient = 1.0 / (dim + 1)
        coordinate = xyz[:, dim : dim + 1]
        if dim % 2 == 0:
            derivative = coefficient * 2.0 * math.pi * torch.cos(
                2.0 * math.pi * coordinate
            )
        else:
            derivative = -coefficient * 2.0 * math.pi * torch.sin(
                2.0 * math.pi * coordinate
            )
        derivatives.append(derivative)
    return torch.cat(derivatives, dim=1)


def scalar_laplacian(xyz):
    return -(2.0 * math.pi) ** 2 * scalar_field(xyz)


def feature_field(xyz, num_components):
    component = torch.arange(1, num_components + 1, dtype=xyz.dtype, device=xyz.device)[None, :]
    result = torch.zeros((xyz.shape[0], num_components), dtype=xyz.dtype, device=xyz.device)
    for dim in range(xyz.shape[1]):
        phase = 0.17 * (dim + 1) * component
        result = result + torch.sin(2.0 * math.pi * xyz[:, dim : dim + 1] + phase)
    return result


@pytest.mark.parametrize("operator_type", OPERATORS.values(), ids=OPERATORS)
def test_multicomponent_matrix_and_non_matrix_operators_match(operator_type, field_case, periodic_particle_factory):
    # create a multicomponent field
    spatial_dim, num_components, resolution, smoothing_length = field_case
    particle, x2y = periodic_particle_factory(
        resolution, spatial_dim=spatial_dim, smoothing_length=smoothing_length
    )
    values = feature_field(particle.xyz.source, num_components)
    particle.add_field("field", values)
    operator = operator_type(particle, x2y, "density", "mass")

    # compare jacobian implementations
    jacobian = operator.jacobian("field")
    assert jacobian.shape == (values.shape[0], num_components, spatial_dim)
    if num_components == 1:
        torch.testing.assert_close(operator.gradient("field"), jacobian[:, 0])
    for dim, (matrix, boundary_info) in enumerate(operator.jacobian_matrix()):
        torch.testing.assert_close(matrix @ values, jacobian[:, :, dim])
        assert boundary_info["matrix"].shape[1] == 0

    # compare laplacian implementations
    laplacian = operator.laplacian("field")
    assert laplacian.shape == values.shape
    laplacian_matrix, boundary_info = operator.laplacian_matrix()
    torch.testing.assert_close(laplacian_matrix @ values, laplacian)
    assert boundary_info["matrix"].shape[1] == 0

    if operator_type is LSSPH:
        # compare LSSPH hessian implementations
        hessian = operator.hessian("field")
        if num_components == 1:
            assert hessian.shape == (values.shape[0], spatial_dim, spatial_dim)
        else:
            assert hessian.shape == (
                values.shape[0],
                num_components,
                spatial_dim,
                spatial_dim,
            )
        for dim_i, matrices in enumerate(operator.hessian_matrix()):
            for dim_j, (matrix, boundary_info) in enumerate(matrices):
                if num_components == 1:
                    from_operator = hessian[:, dim_i, dim_j : dim_j + 1]
                else:
                    from_operator = hessian[:, :, dim_i, dim_j]
                torch.testing.assert_close(matrix @ values, from_operator)
                assert boundary_info["matrix"].shape[1] == 0


@pytest.mark.parametrize("operator_type", OPERATORS.values(), ids=OPERATORS)
@pytest.mark.parametrize(
    ("spatial_dim", "resolution", "smoothing_length"),
    [
        pytest.param(2, 8, 0.16, id="2d"),
        pytest.param(3, 4, 0.35, id="3d"),
    ],
)
def test_spatial_vector_operators_match_their_matrices(
    operator_type,
    spatial_dim,
    resolution,
    smoothing_length,
    periodic_particle_factory,
):
    particle, x2y = periodic_particle_factory(
        resolution,
        spatial_dim=spatial_dim,
        smoothing_length=smoothing_length,
    )
    vector = feature_field(particle.xyz.source, spatial_dim)
    particle.add_field("vector", vector)
    operator = operator_type(particle, x2y, "density", "mass")
    matrices = [entry[0] for entry in operator.divergence_matrix()]

    # compare divergence implementations
    divergence_from_matrix = sum(
        matrix @ vector[:, dim : dim + 1]
        for dim, matrix in enumerate(matrices)
    )
    torch.testing.assert_close(divergence_from_matrix, operator.divergence("vector"))

    # compare rotation implementations
    if spatial_dim == 2:
        rotation_from_matrix = (
            matrices[0] @ vector[:, 1:2] - matrices[1] @ vector[:, 0:1]
        )
    else:
        rotation_from_matrix = torch.cat(
            [
                matrices[1] @ vector[:, 2:3] - matrices[2] @ vector[:, 1:2],
                matrices[2] @ vector[:, 0:1] - matrices[0] @ vector[:, 2:3],
                matrices[0] @ vector[:, 1:2] - matrices[1] @ vector[:, 0:1],
            ],
            dim=1,
        )
    torch.testing.assert_close(rotation_from_matrix, operator.rotation("vector"))


@pytest.mark.parametrize("operator_type", OPERATORS.values(), ids=OPERATORS)
def test_matrix_and_non_matrix_operators_match_with_boundary_particles(operator_type):
    # create source and boundary positions
    dtype = torch.float64
    source_xyz = torch.tensor(
        [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]],
        dtype=dtype,
    )
    boundary_xyz = torch.tensor(
        [[-1.5, 0.0], [1.5, 0.0], [0.0, -1.5], [0.0, 1.5]],
        dtype=dtype,
    )
    target_xyz = torch.cat([source_xyz, boundary_xyz], dim=0)

    # build the source-to-all relation
    r_ij = (target_xyz[None, :, :] - source_xyz[:, None, :]).permute(0, 2, 1)
    l2_r_ij = torch.linalg.vector_norm(r_ij, dim=1, keepdim=True)
    x2y = SimpleNamespace(
        source="source",
        target="all",
        num_source=source_xyz.shape[0],
        num_target=target_xyz.shape[0],
        indices=torch.arange(target_xyz.shape[0]).repeat(source_xyz.shape[0], 1),
        unique_mask=torch.zeros_like(l2_r_ij, dtype=torch.bool),
        r_ij=r_ij,
        l2_r_ij=l2_r_ij,
    )

    # assemble particle attributes
    volume = torch.ones((target_xyz.shape[0], 1), dtype=dtype)
    false_source = torch.zeros((source_xyz.shape[0], 1), dtype=torch.bool)
    field_all = target_xyz[:, 0:1] ** 2 + 0.5 * target_xyz[:, 1:2]
    particle = SimpleNamespace(
        sim_dim=2,
        dtype=dtype,
        device=torch.device("cpu"),
        particle_spacing=1.0,
        h=1.0,
        kernel_radius=3.0,
        eta=2.5e-5,
        kernel="quintic",
        density=SimpleNamespace(source=volume[:4], all=volume),
        mass=SimpleNamespace(source=volume[:4], all=volume),
        free_surface=SimpleNamespace(source=false_source),
        sub_free_surface=SimpleNamespace(source=false_source),
        splash=SimpleNamespace(source=false_source),
        field=SimpleNamespace(source=field_all[: source_xyz.shape[0]], all=field_all),
    )
    operator = operator_type(particle, x2y, "density", "mass")

    # combine source and boundary gradients
    for dim, (source_matrix, boundary_info) in enumerate(operator.gradient_matrix()):
        boundary_matrix = boundary_info["matrix"]
        from_matrix = (
            source_matrix @ particle.field.source
            + boundary_diag(boundary_matrix) @ particle.field.source
            + boundary_matrix @ field_all[source_xyz.shape[0] :]
        )
        torch.testing.assert_close(
            from_matrix, operator.gradient("field")[:, dim : dim + 1]
        )

    # combine source and boundary laplacians
    source_matrix, boundary_info = operator.laplacian_matrix()
    boundary_matrix = boundary_info["matrix"]
    from_matrix = (
        source_matrix @ particle.field.source
        + boundary_diag(boundary_matrix) @ particle.field.source
        + boundary_matrix @ field_all[source_xyz.shape[0] :]
    )
    torch.testing.assert_close(from_matrix, operator.laplacian("field"))


def operator_errors(operator_type, spatial_dim, resolution, periodic_particle_factory):
    spacing = 1.0 / resolution
    smoothing_length = 0.45 * math.sqrt(spacing)
    particle, x2y = periodic_particle_factory(
        resolution,
        spatial_dim=spatial_dim,
        smoothing_length=smoothing_length,
    )
    particle.add_field("scalar", scalar_field(particle.xyz.source))
    operator = operator_type(particle, x2y, "density", "mass")

    gradient_error = torch.sqrt(
        torch.mean((operator.gradient("scalar") - scalar_gradient(particle.xyz.source)) ** 2)
    )
    laplacian_error = torch.sqrt(
        torch.mean(
            (operator.laplacian("scalar") - scalar_laplacian(particle.xyz.source)) ** 2
        )
    )
    return float(gradient_error), float(laplacian_error)


@pytest.mark.parametrize("operator_type", OPERATORS.values(), ids=OPERATORS)
@pytest.mark.parametrize(
    ("spatial_dim", "coarse_resolution", "fine_resolution"),
    [
        pytest.param(2, 12, 24, id="2d"),
        pytest.param(3, 6, 10, id="3d"),
    ],
)
def test_gradient_and_laplacian_converge_in_space(
    operator_type,
    spatial_dim,
    coarse_resolution,
    fine_resolution,
    periodic_particle_factory,
):
    # compare coarse and fine errors
    coarse = operator_errors(
        operator_type, spatial_dim, coarse_resolution, periodic_particle_factory
    )
    fine = operator_errors(
        operator_type, spatial_dim, fine_resolution, periodic_particle_factory
    )

    assert fine[0] < 0.75 * coarse[0], (
        f"{operator_type.__name__} gradient did not converge: "
        f"coarse={coarse[0]:.6e}, fine={fine[0]:.6e}"
    )
    assert fine[1] < 0.75 * coarse[1], (
        f"{operator_type.__name__} laplacian did not converge: "
        f"coarse={coarse[1]:.6e}, fine={fine[1]:.6e}"
    )
