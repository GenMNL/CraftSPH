from types import SimpleNamespace
import pytest
import torch
from tests.cases import LINEAR_SOLVERS


DTYPE = torch.float64


@pytest.mark.parametrize(
    ("solver_type", "matrix_type"),
    LINEAR_SOLVERS.values(),
    ids=LINEAR_SOLVERS,
)
@pytest.mark.parametrize("sparse", [False, True])
def test_linear_solver_recovers_known_solution(solver_type, matrix_type, sparse, linear_matrix_factory):
    # create a solvable linear system
    matrix = linear_matrix_factory(matrix_type, dtype=DTYPE)
    particle = SimpleNamespace(eta=1.0e-30)
    expected = torch.tensor([[1.0], [-2.0], [3.0]], dtype=DTYPE)
    right_hand_side = matrix @ expected
    system_matrix = matrix.to_sparse_coo() if sparse else matrix

    # solve the dense or sparse system
    solver = solver_type(particle, pre_conditioning=None)
    actual = solver.solve(
        system_matrix,
        right_hand_side,
        torch.zeros_like(expected),
        threshold=1.0e-12,
    )

    torch.testing.assert_close(actual, expected, rtol=1.0e-9, atol=1.0e-10)
    assert particle.PPE_res < 1.0e-12
    assert particle.PPE_iter <= expected.shape[0]
