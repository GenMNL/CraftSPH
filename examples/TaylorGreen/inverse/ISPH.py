import math
from time import perf_counter
import torch
from tqdm import tqdm
from craft_sph.boundary_conditions import BoundaryConditions
from craft_sph.boundary_conditions_linear_equation import BoundaryConditionsLinearEquation
from craft_sph.functions_and_operators import FunctionsAndOperators
from craft_sph.neighbor_search import NeighborSearch
from craft_sph.save import save_csv_from_value
from craft_sph.time_integration import TimeIntegration

class Solver:
    def __init__(self, particle):
        self.particle = particle
        self.device = particle.device
        self.dtype = particle.dtype
        self._initialization()

    def _initialization(self):
        self.log_nu = torch.nn.Parameter(torch.log(torch.as_tensor(self.particle.initial_nu, dtype=self.dtype, device=self.device)))
        self.optimizer = torch.optim.Adam([self.log_nu], lr=self.particle.lr)
        self.gt_nu = torch.as_tensor(self.particle.gt_nu, dtype=self.dtype, device=self.device)

        self.initial_particle_state = {}
        for name in self.particle.info_variables:
            variable = getattr(self.particle, name)
            self.initial_particle_state[name] = {key: getattr(variable, key).detach().clone() for key in self.particle.object_keys}

        self._set_viscosity()

    def step(self, epoch):
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        calculation_start_time = perf_counter()

        # run simulation to the end of the time
        loss = self._run_simulation_to_end()
        simulation_steps = self.particle.current_step

        # optimization
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        for name, values in self.initial_particle_state.items():
            variable = getattr(self.particle, name)
            for key, value in values.items():
                setattr(variable, key, value.clone())
        self._set_viscosity()

        self.particle.current_step = epoch
        self.particle.total_time = self.particle.end_time
        self.particle.inverse_loss = loss.item()
        self.particle.identified_nu = torch.exp(self.log_nu).item()

        save_csv_from_value(
            self.particle,
            ["epoch", "loss", "nu"],
            [epoch, self.particle.inverse_loss, self.particle.identified_nu],
            "identified_nu_timeseries",
        )
        self.particle.end_step()

        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        calculation_time = perf_counter() - calculation_start_time
        save_csv_from_value(
            self.particle,
            ["calculation_time", "simulation_steps", "time_per_step"],
            [calculation_time, simulation_steps, calculation_time/simulation_steps],
            "calculation_time",
        )

    def _run_simulation_to_end(self):
        self.particle.save_step = 0
        self.particle.next_save_time = 0.0
        self.particle.current_step = 0
        self.particle.total_time = 0.0
        self.update_theoretical_values()

        original_out_log = self.particle.out_log
        self.particle.out_log = None
        self.particle.end_step()

        pbar = tqdm(
            total=self.particle.end_time,
            desc="Simulation",
            leave=False,
            bar_format="{l_bar}{bar}| {percentage:3.0f}% [{elapsed}<{remaining}, {postfix}]",
        )
        while self.particle.total_time + self.particle.eta < self.particle.end_time:
            loss = self._run_simulation()
            pbar.update(float(self.particle.dt))
            pbar.set_postfix_str(f"step={self.particle.current_step:8d} time={self.particle.total_time:12.6e} dt={self.particle.dt:10.3e}")

        pbar.close()
        self.particle.out_log = original_out_log
        return loss

    def _run_simulation(self):
        with torch.no_grad():
            self.particle.start_step(velocity="u")

            NeighborSearch.update_neighbor(self.particle, source="sensor", target="fluid")
            NeighborSearch.update_neighbor(self.particle, source="fluid", target="all")
            NeighborSearch.update_neighbor(self.particle, source="VM", target="fluid")

            self.func_op = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")
            self.BC = BoundaryConditions(self.particle, x2y="VM2fluid", density="rho", mass="m")
            self.BCLE = BoundaryConditionsLinearEquation(self.particle, x2y="VM2fluid", density="rho", mass="m")

            self.particle.u.wall = self.BC.slip("u", "normal_vector")

        final_step = self.particle.total_time + self.particle.eta >= self.particle.end_time
        with torch.set_grad_enabled(final_step):
            # main calculation
            self.prediction_step()
            with torch.no_grad():
                self.solver_pressure_Poisson_equation()
            self.correction_step()

            # cal loss
            loss = self.cal_loss() if final_step else None

        with torch.no_grad():
            # time integration
            xyz_pde = TimeIntegration.Euler(self.particle.xyz.fluid, self.particle.u.fluid, self.particle.dt)

            # shifting
            delta_r_ops = self.func_op.optimized_particle_shifting(C_shift=0.3)
            self.particle.xyz.fluid = xyz_pde + delta_r_ops

            self.update_theoretical_values()
            self.particle.end_step()

        return loss

    def prediction_step(self):
        lap_u = self.func_op.laplacian("u")
        self.particle.force_viscosity.fluid = self.particle.nu_initial.fluid*lap_u
        self.particle.u_ast.fluid = TimeIntegration.Euler(self.particle.u.fluid, self.particle.force_viscosity.fluid, self.particle.dt)
        self.particle.u_ast.wall = self.BC.slip("u_ast", "normal_vector")

    def solver_pressure_Poisson_equation(self):
        A_matrix, A_matrix_boundary = self.func_op.laplacian_matrix()

        rho_initial = getattr(self.particle.rho_initial, self.func_op.x2y.source)
        u_ast_divergence = self.func_op.divergence("u_ast")
        b_vector = rho_initial*u_ast_divergence/self.particle.dt

        A_matrix, b_vector = self.BCLE.Neumann_boundary(
            A_matrix, A_matrix_boundary, b_vector, "wall",
            value=0.0, distance_from_boundary="dist_wall",
        )

        self.particle.p.fluid = self.func_op.solve_linear_equation(A_matrix, b_vector)
        self.particle.p.fluid = self.func_op.shift_field_to_reference("p", 0.0)

    def correction_step(self):
        self.particle.p.wall = self.BC.Neumann("p", "dist_wall", 0.0)

        grad_p = self.func_op.gradient("p")
        self.particle.force_pressure.fluid = -grad_p/self.particle.rho_initial.fluid
        self.particle.u.fluid = TimeIntegration.Euler(self.particle.u_ast.fluid, self.particle.force_pressure.fluid, self.particle.dt)

    def _set_viscosity(self):
        nu = torch.exp(self.log_nu)
        for key in self.particle.object_keys:
            for variable in [self.particle.nu_initial, self.particle.nu, self.particle.nu_SPH]:
                setattr(variable, key, torch.ones_like(getattr(variable, key))*nu)

    def update_theoretical_values(self):
        xyz = self.particle.xyz.all
        rho = self.particle.rho_initial.all
        x = xyz[:, 0]
        y = xyz[:, 1]

        velocity_decay = torch.exp(-2*math.pi**2*self.gt_nu*self.particle.total_time)
        u = velocity_decay*torch.sin(math.pi*x)*torch.cos(math.pi*y)
        v = -velocity_decay*torch.cos(math.pi*x)*torch.sin(math.pi*y)
        self.particle.u_theoretical.all = torch.stack([u, v], dim=1)

        pressure_decay = torch.exp(-4*math.pi**2*self.gt_nu*self.particle.total_time)
        self.particle.p_theoretical.all = 0.25*rho*pressure_decay*(torch.cos(2*math.pi*x) + torch.cos(2*math.pi*y))[:, None]

    def cal_loss(self):
        self.update_theoretical_values()

        func_op_sensor = FunctionsAndOperators(self.particle, x2y="sensor2fluid", density="rho", mass="m")
        predicted_velocity = func_op_sensor.SPH_interpolation("u", normalization=True)
        target_velocity = func_op_sensor.SPH_interpolation("u_theoretical", normalization=True)

        return torch.mean((predicted_velocity - target_velocity)**2)
