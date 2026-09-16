from types import SimpleNamespace
import pytest
import torch
from tests.cases import KERNELS
from craft_sph import ParticleState
from craft_sph.boundary_conditions import BoundaryConditions
from craft_sph.kernel import KernelFunction


def make_kernel(kernel, spatial_dim, *, dtype=torch.float64, device="cpu"):
    device = torch.device(device)
    h = 0.8

    # create a kernel particle
    particle = SimpleNamespace(
        kernel=kernel,
        sim_dim=spatial_dim,
        h=h,
        eta=0.0001 * (h / 2.0) ** 2,
        dtype=dtype,
        device=device,
    )
    return KernelFunction(particle, density="density", mass="mass")


def make_boundary(interpolated, spatial_dim):
    # create a boundary particle
    particle = SimpleNamespace(
        sim_dim=spatial_dim,
        dtype=interpolated.dtype,
        device=interpolated.device,
        eta=1.0e-12,
        normal=SimpleNamespace(boundary=torch.eye(spatial_dim, dtype=interpolated.dtype, device=interpolated.device)),
        distance=SimpleNamespace(
            boundary=torch.linspace(0.2, 0.4, spatial_dim, dtype=interpolated.dtype, device=interpolated.device)[:, None]
        ),
    )

    # initialize the boundary condition
    boundary = BoundaryConditions.__new__(BoundaryConditions)
    boundary.particle = particle
    boundary.x2y = SimpleNamespace(source="boundary", target="source")
    boundary.key_rho = "density"
    boundary.key_m = "mass"
    boundary.SPH_interpolation = lambda _name, normalization=False: interpolated
    return boundary


def make_linear_matrix(matrix_type, *, dtype=torch.float64, device="cpu"):
    if matrix_type == "symmetric":
        values = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]
    elif matrix_type == "nonsymmetric":
        values = [[4.0, 1.0, 0.0], [2.0, 3.0, 1.0], [0.0, -1.0, 2.0]]
    else:
        raise ValueError(f"Unknown matrix type: {matrix_type}")
    return torch.tensor(values, dtype=dtype, device=device)


def make_periodic_particle(
    resolution,
    *,
    spatial_dim=2,
    operator="classical_sph",
    kernel="quintic",
    smoothing_length=None,
    dtype=torch.float64,
    device="cpu",
):
    """Create a uniform periodic particle set without file I/O."""
    device = torch.device(device)
    spacing = 1.0 / resolution
    if smoothing_length is None:
        smoothing_length = 1.4 * spacing

    # create periodic particle positions
    axis = torch.arange(resolution, dtype=dtype, device=device) * spacing
    coordinate_grids = torch.meshgrid(*([axis] * spatial_dim), indexing="ij")
    xyz = torch.stack([coordinate.reshape(-1) for coordinate in coordinate_grids], dim=1)

    # calculate periodic distances
    r_ij_all = xyz[None, :, :] - xyz[:, None, :]
    r_ij_all = r_ij_all - torch.round(r_ij_all)
    distance_all = torch.linalg.vector_norm(r_ij_all, dim=2)

    # select neighbors within the kernel support
    kernel_radius = KERNELS[kernel][1] * smoothing_length
    valid = distance_all <= kernel_radius + torch.finfo(dtype).eps
    neighbor_counts = valid.sum(dim=1)
    if not torch.all(neighbor_counts == neighbor_counts[0]):
        raise AssertionError("Periodic grid must have the same neighbor count in every row.")

    num_particles = xyz.shape[0]
    max_neighbors = int(neighbor_counts[0])

    # pack neighbor tensors
    indices = torch.nonzero(valid, as_tuple=False)[:, 1].reshape(num_particles, max_neighbors)
    r_ij = r_ij_all[valid].reshape(num_particles, max_neighbors, spatial_dim).permute(0, 2, 1)
    l2_r_ij = distance_all[valid].reshape(num_particles, 1, max_neighbors)

    # assemble the neighbor relation
    x2y = SimpleNamespace(
        source="source",
        target="source",
        num_source=num_particles,
        num_target=num_particles,
        indices=indices,
        unique_mask=torch.zeros((num_particles, 1, max_neighbors), dtype=torch.bool, device=device),
        r_ij=r_ij,
        l2_r_ij=l2_r_ij,
    )

    # assemble the particle state
    particle = ParticleState(
        xyz,
        h=smoothing_length,
        kernel=kernel,
        operator=operator,
        particle_spacing=spacing,
        fields={
            "density": torch.ones((num_particles, 1), dtype=dtype, device=device),
            "mass": torch.full((num_particles, 1), spacing**spatial_dim, dtype=dtype, device=device),
            "free_surface": torch.zeros((num_particles, 1), dtype=torch.bool, device=device),
            "sub_free_surface": torch.zeros((num_particles, 1), dtype=torch.bool, device=device),
            "splash": torch.zeros((num_particles, 1), dtype=torch.bool, device=device),
        },
    )
    particle.neighbor.source2source = x2y
    return particle, x2y


@pytest.fixture
def periodic_particle_factory():
    return make_periodic_particle


@pytest.fixture
def kernel_factory():
    return make_kernel


@pytest.fixture
def boundary_factory():
    return make_boundary


@pytest.fixture
def linear_matrix_factory():
    return make_linear_matrix


@pytest.fixture(
    params=[
        ("cpu", torch.float32),
        ("cpu", torch.float64),
        ("cuda", torch.float32),
        ("cuda", torch.float64),
    ],
    ids=["cpu-float32", "cpu-float64", "cuda-float32", "cuda-float64"],
)
def runtime(request):
    device, dtype = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if device == "cuda":
        device = f"cuda:{torch.cuda.current_device()}"
    return torch.device(device), dtype


@pytest.fixture(
    params=[
        (2, 1, 8, 0.16),
        (2, 5, 8, 0.16),
        (2, 16, 8, 0.16),
        (3, 1, 4, 0.35),
        (3, 5, 4, 0.35),
        (3, 16, 4, 0.35),
    ],
    ids=["2d-1c", "2d-5c", "2d-16c", "3d-1c", "3d-5c", "3d-16c"],
)
def field_case(request):
    return request.param
