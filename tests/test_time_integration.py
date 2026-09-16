import math
import pytest
import torch
from craft_sph import ParticleState, SPHSimulationState
from craft_sph.time_integration import TimeIntegration


DTYPE = torch.float64


def rk4_step(value, dt):
    # advance through the Runge-Kutta stages
    k1 = value
    k2 = TimeIntegration.RK4(value, dt, stage=1, k1=k1)
    k3 = TimeIntegration.RK4(value, dt, stage=2, k2=k2)
    k4 = TimeIntegration.RK4(value, dt, stage=3, k3=k3)
    return TimeIntegration.RK4(value, dt, stage=4, k1=k1, k2=k2, k3=k3, k4=k4)


def integrate_rk4(step_size):
    value = torch.tensor([1.0], dtype=DTYPE)
    for _ in range(round(1.0 / step_size)):
        value = rk4_step(value, step_size)
    return value


def test_rk4_has_fourth_order_time_convergence():
    # compare coarse and fine errors
    coarse_error = abs(integrate_rk4(0.2).item() - math.e)
    fine_error = abs(integrate_rk4(0.1).item() - math.e)

    assert fine_error < coarse_error / 12.0


def test_euler_and_adams_bashforth_formulas():
    value = torch.tensor([2.0], dtype=DTYPE)
    current_rate = torch.tensor([3.0], dtype=DTYPE)
    previous_rate = torch.tensor([1.0], dtype=DTYPE)

    torch.testing.assert_close(TimeIntegration.Euler(value, current_rate, 0.25), torch.tensor([2.75], dtype=DTYPE))
    torch.testing.assert_close(
        TimeIntegration.Adams_Bashforth2(
            value, 0.25, k1=current_rate, k0=previous_rate
        ),
        torch.tensor([3.0], dtype=DTYPE),
    )


def test_dynamic_time_step_constraints():
    xyz = torch.zeros((2, 2), dtype=DTYPE)
    particle = ParticleState(
        xyz,
        h=0.5,
        kernel="quintic",
        operator="classical_sph",
        fields={
            "velocity": torch.tensor([[3.0, 4.0], [0.0, 0.0]], dtype=DTYPE),
            "acceleration": torch.tensor([[0.0, 4.0], [0.0, 0.0]], dtype=DTYPE),
            "viscosity": torch.tensor([[0.2], [0.1]], dtype=DTYPE),
        },
    )
    particle.sound_speed = 10.0
    particle.total_time = 0.0
    particle.end_time = 10.0

    # check each supported constraint
    cases = [
        ("upper", 0.2, {}, 0.2),
        ("advection", 0.3, {"velocity": "velocity"}, 0.3*particle.h/(5.0 + particle.eta)),
        ("acoustic", 0.3, {"velocity": "velocity"}, 0.3*particle.h/(particle.sound_speed + 5.0 + particle.eta)),
        ("acceleration", 0.3, {"acceleration": "acceleration"}, 0.3*math.sqrt(particle.h/(4.0 + particle.eta))),
        ("viscous_diffusion", 0.3, {"viscosity": "viscosity"}, 0.3*particle.h**2/(0.2 + particle.eta)),
    ]
    for name, value, arguments, expected in cases:
        particle.dt_constraints = {name: value}
        SPHSimulationState.dt_from_constraints(particle, **arguments)
        assert particle.dt == pytest.approx(float(expected))


@pytest.mark.parametrize("stage", [0, 5])
def test_rk4_rejects_invalid_stage(stage):
    with pytest.raises(ValueError):
        TimeIntegration.RK4(torch.tensor([1.0]), 0.1, stage=stage)
