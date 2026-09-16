from types import SimpleNamespace
import pytest
import torch
from tests.cases import KERNELS


DTYPE = torch.float64


def relation(distance, spatial_dim, *, masked=False):
    displacement = torch.zeros((1, spatial_dim, 1), dtype=DTYPE)
    displacement[:, 0, :] = distance
    return SimpleNamespace(
        r_ij=displacement,
        l2_r_ij=torch.tensor([[[abs(distance)]]], dtype=DTYPE),
        unique_mask=torch.tensor([[[masked]]]),
    )


@pytest.mark.parametrize("kernel", KERNELS, ids=KERNELS)
@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_kernel_is_symmetric_and_gradient_is_antisymmetric(kernel, spatial_dim, kernel_factory):
    # evaluate opposite radial directions
    function = kernel_factory(kernel, spatial_dim)
    positive = relation(0.37 * function.particle.h, spatial_dim)
    negative = relation(-0.37 * function.particle.h, spatial_dim)

    weight_positive = function.kernel_function.W_ij(positive)
    weight_negative = function.kernel_function.W_ij(negative)
    gradient_positive = function.kernel_function.D1_W_ij(positive)
    gradient_negative = function.kernel_function.D1_W_ij(negative)

    torch.testing.assert_close(weight_positive, weight_negative)
    torch.testing.assert_close(gradient_positive, -gradient_negative)
    assert weight_positive.item() > 0.0


@pytest.mark.parametrize(
    ("kernel", "support"),
    [(name, values[1]) for name, values in KERNELS.items()],
    ids=KERNELS,
)
@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_kernel_is_zero_outside_support_and_for_masked_neighbors(kernel, support, spatial_dim, kernel_factory):
    function = kernel_factory(kernel, spatial_dim)
    outside = relation((support + 0.01) * function.particle.h, spatial_dim)
    masked = relation(0.25 * function.particle.h, spatial_dim, masked=True)

    assert function.kernel_function.W_ij(outside).item() == 0.0
    assert torch.count_nonzero(function.kernel_function.D1_W_ij(outside)) == 0
    assert function.kernel_function.W_ij(masked).item() == 0.0
    assert torch.count_nonzero(function.kernel_function.D1_W_ij(masked)) == 0


@pytest.mark.parametrize("kernel", KERNELS, ids=KERNELS)
@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_kernel_gradient_matches_finite_difference(kernel, spatial_dim, kernel_factory):
    # create a differentiable distance
    function = kernel_factory(kernel, spatial_dim)
    distance = 0.37 * function.particle.h
    step = 1.0e-6 * function.particle.h

    # approximate the directional derivative
    weight_after = function.kernel_function.W_ij(relation(distance - step, spatial_dim))
    weight_before = function.kernel_function.W_ij(relation(distance + step, spatial_dim))
    numerical = (weight_after - weight_before) / (2.0 * step)
    analytical = function.kernel_function.D1_W_ij(relation(distance, spatial_dim))[:, 0:1, :]

    torch.testing.assert_close(analytical, numerical, rtol=1.0e-4, atol=1.0e-8)


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_quintic_kernel_is_normalized(spatial_dim, kernel_factory):
    # sample the radial support
    function = kernel_factory("quintic", spatial_dim)
    radius = torch.linspace(0.0, 3.0 * function.particle.h, steps=20_001, dtype=DTYPE)
    displacement = torch.zeros((1, spatial_dim, radius.numel()), dtype=DTYPE)
    displacement[:, 0, :] = radius
    relation_over_radius = SimpleNamespace(
        r_ij=displacement,
        l2_r_ij=radius.reshape(1, 1, -1),
        unique_mask=torch.zeros((1, 1, radius.numel()), dtype=torch.bool),
    )

    weight = function.kernel_function.W_ij(relation_over_radius).reshape(-1)
    surface_measure = 2.0 * torch.pi if spatial_dim == 2 else 4.0 * torch.pi

    # integrate over the radial volume
    integral = surface_measure * torch.trapezoid(weight * radius ** (spatial_dim - 1), radius)

    torch.testing.assert_close(
        integral, torch.tensor(1.0, dtype=DTYPE), rtol=1.0e-8, atol=1.0e-8
    )
