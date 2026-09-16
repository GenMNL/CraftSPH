from types import SimpleNamespace
import pytest
import torch
from tests.cases import KERNELS, LINEAR_SOLVERS, OPERATORS
from craft_sph.neighbors.bucket_search import bucket_search
from craft_sph.neighbors.update_bucket import (
    count_max_sampling,
    num_bucket_and_stride_list,
    update_bucket,
)
from craft_sph.time_integration import TimeIntegration


def tolerances(dtype):
    return {"rtol": 1.0e-4, "atol": 1.0e-5} if dtype == torch.float32 else {"rtol": 1.0e-8, "atol": 1.0e-10}


@pytest.mark.parametrize("kernel", KERNELS, ids=KERNELS)
def test_kernel_runtime_compatibility(kernel, runtime, kernel_factory):
    # create differentiable kernel inputs
    device, dtype = runtime
    function = kernel_factory(kernel, 3, dtype=dtype, device=device)
    h = function.particle.h
    source = torch.linspace(0.13, -0.21, 3, dtype=dtype, device=device).requires_grad_()
    target = source.detach() + h * torch.tensor(
        [0.37, 0.21, 0.13], dtype=dtype, device=device
    )
    r_ij = (target - source).reshape(1, 3, 1)
    relation = SimpleNamespace(
        r_ij=r_ij,
        l2_r_ij=torch.linalg.vector_norm(r_ij, dim=1, keepdim=True),
        unique_mask=torch.zeros((1, 1, 1), dtype=torch.bool, device=device),
    )

    # compare analytical and automatic gradients
    weight = function.kernel_function.W_ij(relation)
    analytical = function.kernel_function.D1_W_ij(relation)[0, :, 0]
    automatic = torch.autograd.grad(weight.sum(), source)[0]

    assert weight.dtype == dtype and weight.device == device
    atol = 1.0e-5 if dtype == torch.float32 else 1.0e-8
    torch.testing.assert_close(analytical, automatic, rtol=1.0e-4, atol=atol)


@pytest.mark.parametrize("operator_type", OPERATORS.values(), ids=OPERATORS)
def test_operator_runtime_compatibility(operator_type, runtime, periodic_particle_factory):
    # create a multicomponent field
    device, dtype = runtime
    particle, x2y = periodic_particle_factory(6, smoothing_length=0.22, dtype=dtype, device=device)
    num_particles = particle.xyz.source.shape[0]
    field = torch.linspace(
        -0.7,
        0.9,
        steps=num_particles * 5,
        dtype=dtype,
        device=device,
    ).reshape(num_particles, 5).requires_grad_()
    particle.add_field("field", field)
    operator = operator_type(particle, x2y, "density", "mass")

    # compare matrix operator results
    jacobian = operator.jacobian("field")
    laplacian = operator.laplacian("field")
    for dim, (matrix, _) in enumerate(operator.jacobian_matrix()):
        torch.testing.assert_close(matrix @ field, jacobian[:, :, dim], **tolerances(dtype))
    laplacian_matrix, _ = operator.laplacian_matrix()
    torch.testing.assert_close(laplacian_matrix @ field, laplacian, **tolerances(dtype))

    # differentiate the operator output
    gradient = torch.autograd.grad(
        jacobian.square().mean() + laplacian.square().mean(), field
    )[0]
    assert gradient.dtype == dtype and gradient.device == device
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize(
    ("solver_type", "matrix_type"),
    LINEAR_SOLVERS.values(),
    ids=LINEAR_SOLVERS,
)
@pytest.mark.parametrize("sparse", [False, True])
def test_linear_solver_runtime_compatibility(
    solver_type, matrix_type, sparse, runtime, linear_matrix_factory
):
    # create a runtime-specific linear system
    device, dtype = runtime
    matrix = linear_matrix_factory(matrix_type, dtype=dtype, device=device)
    expected = torch.tensor([[1.0], [-2.0], [3.0]], dtype=dtype, device=device)
    right_hand_side = matrix @ expected
    system_matrix = matrix.to_sparse_coo() if sparse else matrix
    eta = 1.0e-12 if dtype == torch.float32 else 1.0e-30
    threshold = 1.0e-5 if dtype == torch.float32 else 1.0e-12
    particle = SimpleNamespace(eta=eta)

    # solve the dense or sparse system
    actual = solver_type(particle, pre_conditioning=None).solve(
        system_matrix,
        right_hand_side,
        torch.zeros_like(expected),
        threshold=threshold,
    )

    assert actual.dtype == dtype and actual.device == device
    torch.testing.assert_close(actual, expected, **tolerances(dtype))


def test_neighbor_search_runtime_compatibility(runtime):
    # create source and target positions
    device, dtype = runtime
    source = torch.tensor(
        [[0.0, 0.0, 0.0], [2.2, 0.0, 0.0]], dtype=dtype, device=device
    )
    target = torch.tensor(
        [[0.2, 0.0, 0.0], [1.1, 0.0, 0.0], [3.0, 0.0, 0.0]],
        dtype=dtype,
        device=device,
    )

    # create bucket indices
    xyz_min = torch.minimum(source.min(dim=0).values, target.min(dim=0).values)
    xyz_max = torch.maximum(source.max(dim=0).values, target.max(dim=0).values)
    num_bucket, strides = num_bucket_and_stride_list(xyz_min, xyz_max, spacing=1.0)
    source_bucket = update_bucket(source, xyz_min, num_bucket, spacing=1.0)
    target_bucket = update_bucket(target, xyz_min, num_bucket, spacing=1.0)

    # search neighboring buckets
    max_sampling = count_max_sampling(torch.cat([source_bucket, target_bucket]), strides)
    indices, mask = bucket_search(source_bucket, target_bucket, strides, max_sampling)

    assert set(indices[0, ~mask[0, 0]].tolist()) == {0, 1}
    assert set(indices[1, ~mask[1, 0]].tolist()) == {1, 2}
    assert indices.device == device and mask.device == device


def test_boundary_condition_runtime_compatibility(runtime, boundary_factory):
    # create boundary values
    device, dtype = runtime
    interpolated = torch.arange(9, dtype=dtype, device=device).reshape(3, 3)
    normal = torch.eye(3, dtype=dtype, device=device)
    boundary = boundary_factory(interpolated, spatial_dim=3)

    # reflect the normal components
    actual = boundary.slip("vector_field", "normal")
    expected = interpolated - 2.0 * torch.sum(
        interpolated * normal, dim=1, keepdim=True
    ) * normal

    assert actual.dtype == dtype and actual.device == device
    torch.testing.assert_close(actual, expected, **tolerances(dtype))


def test_time_integration_runtime_compatibility(runtime):
    # create integration values
    device, dtype = runtime
    value = torch.tensor([[1.0, 2.0]], dtype=dtype, device=device)
    rate = torch.tensor([[0.5, -0.5]], dtype=dtype, device=device)

    # advance one Euler step
    actual = TimeIntegration.Euler(value, rate, dt=0.2)
    expected = value + 0.2 * rate

    assert actual.dtype == dtype and actual.device == device
    torch.testing.assert_close(actual, expected, **tolerances(dtype))
