import pytest
from tests.cases import KERNELS, LINEAR_SOLVERS, OPERATORS
from craft_sph.functions_and_operators import FunctionsAndOperators


@pytest.mark.parametrize("kernel", KERNELS, ids=KERNELS)
def test_kernel_name_selects_registered_implementation(kernel, kernel_factory):
    kernel_type, _ = KERNELS[kernel]
    function = kernel_factory(kernel, spatial_dim=2)

    assert type(function.kernel_function) is kernel_type


@pytest.mark.parametrize(("operator_name", "operator_type"), OPERATORS.items(), ids=OPERATORS)
def test_operator_name_selects_registered_implementation(operator_name, operator_type, periodic_particle_factory):
    particle, _ = periodic_particle_factory(4, operator=operator_name)

    function = FunctionsAndOperators(particle, "source2source", "density", "mass")

    assert type(function.operator_function) is operator_type


@pytest.mark.parametrize(
    ("solver_name", "solver_definition"),
    LINEAR_SOLVERS.items(),
    ids=LINEAR_SOLVERS,
)
def test_linear_solver_name_selects_registered_implementation(solver_name, solver_definition, periodic_particle_factory):
    solver_type, _ = solver_definition
    particle, _ = periodic_particle_factory(4)
    particle.linear_solver = solver_name

    function = FunctionsAndOperators(particle, "source2source", "density", "mass")

    assert type(function.linear_solver) is solver_type
