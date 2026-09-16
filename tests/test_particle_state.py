import pytest
import torch

from tests.cases import KERNELS
from craft_sph import ParticleState, SPHSimulationState
from craft_sph.functions_and_operators import FunctionsAndOperators
from craft_sph.neighbor_search import NeighborSearch


def test_single_object_state_infers_metadata_and_preserves_tensors():
    xyz = torch.tensor([[0.0, 0.0], [0.2, 0.1]], dtype=torch.float64, requires_grad=True)
    field = torch.tensor([[1.0], [2.0]], dtype=torch.float64, requires_grad=True)
    particle = ParticleState(xyz, h=0.3, kernel="quintic", operator="classical_sph", fields={"field": field})

    assert particle.object_keys == ["source"]
    assert particle.object_sets == {"_all": ["source"]}
    assert particle.sim_dim == 2
    assert particle.dtype == xyz.dtype
    assert particle.device == xyz.device
    assert particle.num.source == 2
    assert particle.xyz.source is xyz
    assert particle.field.source is field
    assert particle.kernel_radius == pytest.approx(0.9)


def test_multiple_objects_and_object_sets_share_field_access():
    xyz = {
        "source": torch.tensor([[0.0, 0.0], [0.2, 0.0]], dtype=torch.float64),
        "boundary": torch.tensor([[0.0, 0.2]], dtype=torch.float64),
    }
    field = {
        "source": torch.tensor([[1.0], [2.0]], dtype=torch.float64),
        "boundary": torch.tensor([[3.0]], dtype=torch.float64),
    }
    particle = ParticleState(xyz, h=0.3, kernel="quintic", operator="classical_sph", fields={"field": field}, object_sets={"domain": ["source", "boundary"]})

    assert particle.num._all == 3
    assert particle.num.domain == 3
    torch.testing.assert_close(particle.xyz.domain, torch.cat(list(xyz.values())))
    torch.testing.assert_close(particle.field.domain, torch.cat(list(field.values())))


@pytest.mark.parametrize(("kernel", "definition"), KERNELS.items(), ids=KERNELS)
def test_particle_state_sets_kernel_support_radius(kernel, definition):
    _, radius_factor = definition
    xyz = torch.zeros((1, 2), dtype=torch.float64)

    particle = ParticleState(xyz, h=0.3, kernel=kernel, operator="classical_sph")

    assert particle.kernel_radius == pytest.approx(radius_factor*0.3)


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_particle_state_connects_neighbor_search_operator_and_autograd(runtime, spatial_dim):
    device, dtype = runtime
    axis = torch.tensor([0.0, 0.2], dtype=dtype, device=device)
    grids = torch.meshgrid(*([axis] * spatial_dim), indexing="ij")
    xyz = torch.stack([grid.reshape(-1) for grid in grids], dim=1).requires_grad_()
    field = torch.linspace(0.2, 1.0, xyz.shape[0], dtype=dtype, device=device)[:, None].requires_grad_()
    density = torch.ones((xyz.shape[0], 1), dtype=dtype, device=device)
    mass = torch.full_like(density, 0.2**spatial_dim)
    h = torch.tensor(0.3, dtype=dtype, device=device, requires_grad=True)

    # build a differentiable state without configuration or file I/O
    particle = ParticleState(xyz, h=h, kernel="quintic", operator="classical_sph", fields={"field": field, "density": density, "mass": mass})
    NeighborSearch.update_bucket(particle)
    NeighborSearch.update_neighbor(particle, source="source", target="source")

    # apply the existing operator interface
    function = FunctionsAndOperators(particle, "source2source", "density", "mass")
    output = function.jacobian("field") + function.laplacian("field")[..., None]
    gradients = torch.autograd.grad(output.square().sum(), (field, h))

    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_particle_state_rejects_incomplete_fields():
    xyz = {
        "source": torch.zeros((2, 2), dtype=torch.float64),
        "target": torch.ones((2, 2), dtype=torch.float64),
    }

    with pytest.raises(ValueError, match="must define every particle object"):
        ParticleState(xyz, h=0.3, kernel="quintic", operator="classical_sph", fields={"field": {"source": torch.zeros((2, 1), dtype=torch.float64)}})


def test_particle_state_rejects_reserved_names():
    xyz = torch.zeros((2, 2), dtype=torch.float64)

    with pytest.raises(ValueError, match="Particle object names"):
        ParticleState({"object_sets": xyz}, h=0.3, kernel="quintic", operator="classical_sph")
    with pytest.raises(ValueError, match="particle object set"):
        ParticleState(xyz, h=0.3, kernel="quintic", operator="classical_sph", object_sets={"object_sets": ["source"]})

    particle = ParticleState(xyz, h=0.3, kernel="quintic", operator="classical_sph")
    with pytest.raises(ValueError, match="reserved field name"):
        particle.add_field("add_field", torch.zeros((2, 1), dtype=torch.float64))


def test_particle_state_requires_kernel_and_operator():
    xyz = torch.zeros((2, 2), dtype=torch.float64)

    with pytest.raises(ValueError, match="'kernel' must be specified"):
        ParticleState(xyz, h=0.3, operator="classical_sph")
    with pytest.raises(ValueError, match="'operator' must be specified"):
        ParticleState(xyz, h=0.3, kernel="quintic")


def test_simulation_state_extends_particle_state():
    assert issubclass(SPHSimulationState, ParticleState)
