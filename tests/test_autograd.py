from types import SimpleNamespace
import pytest
import torch
from craft_sph.linear_solver.CG import CG
from tests.cases import KERNELS, LINEAR_SOLVERS, OPERATORS


DTYPE = torch.float64


def kernel_relation(source, target):
    r_ij = (target - source).reshape(1, source.numel(), 1)
    return SimpleNamespace(
        r_ij=r_ij,
        l2_r_ij=torch.linalg.vector_norm(r_ij, dim=1, keepdim=True),
        unique_mask=torch.zeros((1, 1, 1), dtype=torch.bool),
    )


@pytest.mark.parametrize("kernel", KERNELS, ids=KERNELS)
@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_kernel_weight_passes_gradcheck(kernel, spatial_dim, kernel_factory):
    # create differentiable kernel inputs
    function = kernel_factory(kernel, spatial_dim)
    source = torch.linspace(0.13, -0.21, spatial_dim, dtype=DTYPE).requires_grad_()
    direction = torch.linspace(0.37, 0.21, spatial_dim, dtype=DTYPE)
    target = source.detach() + function.particle.h * direction

    def weight(source_position):
        relation = kernel_relation(source_position, target)
        return function.kernel_function.W_ij(relation)

    assert torch.autograd.gradcheck(weight, (source,), eps=1.0e-6, atol=1.0e-5, rtol=1.0e-4)


@pytest.mark.parametrize("kernel", KERNELS, ids=KERNELS)
@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_kernel_analytical_gradient_matches_autograd(kernel, spatial_dim, kernel_factory):
    # create differentiable kernel inputs
    function = kernel_factory(kernel, spatial_dim)
    source = torch.linspace(0.13, -0.21, spatial_dim, dtype=DTYPE).requires_grad_()
    direction = torch.linspace(0.37, 0.21, spatial_dim, dtype=DTYPE)
    target = source.detach() + function.particle.h * direction
    relation = kernel_relation(source, target)

    # compare analytical and automatic gradients
    weight = function.kernel_function.W_ij(relation)
    autograd_gradient = torch.autograd.grad(weight.sum(), source)[0]
    analytical_gradient = function.kernel_function.D1_W_ij(relation)[0, :, 0]

    torch.testing.assert_close(
        analytical_gradient, autograd_gradient, rtol=1.0e-4, atol=1.0e-8
    )


@pytest.mark.parametrize("operator_type", OPERATORS.values(), ids=OPERATORS)
def test_operator_backward_matches_matrix_adjoint(operator_type, field_case, periodic_particle_factory):
    # create a differentiable field
    spatial_dim, num_components, resolution, smoothing_length = field_case
    particle, x2y = periodic_particle_factory(
        resolution, spatial_dim=spatial_dim, smoothing_length=smoothing_length
    )
    field = torch.linspace(
        -0.7, 0.9, steps=particle.xyz.source.shape[0] * num_components, dtype=DTYPE
    ).reshape(-1, num_components).requires_grad_()
    particle.add_field("field", field)
    operator = operator_type(particle, x2y, "density", "mass")

    # create output adjoint vectors
    jacobian_probe = torch.linspace(
        -0.7, 0.9, steps=field.shape[0] * num_components * spatial_dim, dtype=DTYPE
    ).reshape(field.shape[0], num_components, spatial_dim)
    laplacian_probe = torch.linspace(
        0.2, 1.1, steps=field.shape[0] * num_components, dtype=DTYPE
    ).reshape(field.shape[0], num_components)

    # differentiate the operator output
    jacobian = operator.jacobian("field")
    laplacian = operator.laplacian("field")
    assert jacobian.shape == (field.shape[0], num_components, spatial_dim)
    assert laplacian.shape == field.shape
    loss = torch.sum(jacobian * jacobian_probe) + torch.sum(laplacian * laplacian_probe)
    backward_gradient = torch.autograd.grad(loss, field)[0]

    # apply the transposed operator matrices
    expected = torch.zeros_like(field)
    for dim, (matrix, _) in enumerate(operator.jacobian_matrix()):
        expected = expected + matrix.transpose(0, 1) @ jacobian_probe[:, :, dim]
    laplacian_matrix, _ = operator.laplacian_matrix()
    expected = expected + laplacian_matrix.transpose(0, 1) @ laplacian_probe

    torch.testing.assert_close(backward_gradient, expected)
    assert torch.isfinite(backward_gradient).all()


@pytest.mark.parametrize(
    ("solver_type", "matrix_type"),
    LINEAR_SOLVERS.values(),
    ids=LINEAR_SOLVERS,
)
@pytest.mark.parametrize("sparse", [False, True])
def test_linear_solver_backward_matches_exact_adjoint(solver_type, matrix_type, sparse, linear_matrix_factory):
    # create a differentiable linear system
    matrix = linear_matrix_factory(matrix_type, dtype=DTYPE)
    particle = SimpleNamespace(eta=1.0e-30)
    right_hand_side = torch.tensor([[0.7], [-1.3], [2.2]], dtype=DTYPE, requires_grad=True)
    probe = torch.tensor([[0.3], [-0.7], [1.1]], dtype=DTYPE)
    system_matrix = matrix.to_sparse_coo() if sparse else matrix
    solver = solver_type(particle, pre_conditioning=None)

    # differentiate the solver output
    solution = solver.solve(
        system_matrix,
        right_hand_side,
        torch.zeros_like(right_hand_side),
        threshold=1.0e-13,
    )
    loss = torch.sum(solution * probe)
    backward_gradient = torch.autograd.grad(loss, right_hand_side)[0]

    # solve the exact adjoint system
    expected = torch.linalg.solve(matrix.transpose(0, 1), probe)

    torch.testing.assert_close(
        backward_gradient, expected, rtol=1.0e-8, atol=1.0e-10
    )
    assert torch.isfinite(backward_gradient).all()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "CG stopping after an accidentally exact Krylov solve has a discontinuous "
        "iteration count, so differentiating the executed iterations misses the "
        "neighboring third-iteration branch."
    ),
)
def test_cg_early_convergence_backward_matches_exact_adjoint():
    # create a differentiable linear system
    matrix = torch.tensor([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]], dtype=DTYPE)
    right_hand_side = torch.tensor([[1.5], [-0.5], [2.0]], dtype=DTYPE, requires_grad=True)
    probe = torch.tensor([[0.3], [-0.7], [1.1]], dtype=DTYPE)
    particle = SimpleNamespace(eta=1.0e-30)

    # differentiate the solver output
    solution = CG(particle, pre_conditioning=None).solve(
        matrix,
        right_hand_side,
        torch.zeros_like(right_hand_side),
        threshold=1.0e-13,
    )
    backward_gradient = torch.autograd.grad(torch.sum(solution * probe), right_hand_side)[0]
    expected = torch.linalg.solve(matrix.transpose(0, 1), probe)

    assert particle.PPE_iter == 2
    torch.testing.assert_close(
        backward_gradient, expected, rtol=1.0e-8, atol=1.0e-10
    )


def test_velocity_boundary_backward_matches_reflection_matrices(boundary_factory):
    interpolated = torch.tensor([[2.0, 3.0], [-4.0, 5.0]], dtype=DTYPE, requires_grad=True)
    boundary = boundary_factory(interpolated, spatial_dim=2)

    non_slip = boundary.non_slip("vector_field")
    non_slip_gradient = torch.autograd.grad(non_slip.sum(), interpolated, retain_graph=True)[0]
    torch.testing.assert_close(non_slip_gradient, -torch.ones_like(interpolated))

    slip = boundary.slip("vector_field", "normal")
    slip_gradient = torch.autograd.grad(slip.sum(), interpolated)[0]
    expected = torch.tensor([[-1.0, 1.0], [1.0, -1.0]], dtype=DTYPE)
    torch.testing.assert_close(slip_gradient, expected)


def test_neumann_boundary_backward_preserves_field_gradient(boundary_factory):
    interpolated = torch.tensor([[1.0], [3.0]], dtype=DTYPE, requires_grad=True)
    boundary = boundary_factory(interpolated, spatial_dim=2)

    output = boundary.Neumann("scalar_field", "distance", value=2.5)
    gradient = torch.autograd.grad(output.sum(), interpolated)[0]

    torch.testing.assert_close(gradient, torch.ones_like(interpolated))
