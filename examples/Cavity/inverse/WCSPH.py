import csv
import os
from time import perf_counter
import torch
from craft_sph.boundary_conditions import BoundaryConditions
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
        # initilization for rho_SPH
        NeighborSearch.update_bucket(self.particle)
        NeighborSearch.update_neighbor(self.particle, source="fluid", target="all")
        func_op = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")
        rho0_SPH = func_op.SPH_interpolation("rho")
        self.rho0_SPH = float(torch.mean(rho0_SPH, dim=0)[0])
        self.rho0 = float(torch.mode(self.particle.rho.fluid, dim=0)[0])

        # initilization for optimization
        self.lid_velocity_param = torch.nn.Parameter(torch.as_tensor(self.particle.initial_lid_velocity, dtype=self.dtype, device=self.device))
        self.optimizer = torch.optim.Adam([self.lid_velocity_param], lr=self.particle.lr)

        # initilization for optimization information
        self.cavity_length = torch.as_tensor(self.particle.cavity_length, dtype=self.dtype, device=self.device)
        self.reference_nu = torch.mean(self.particle.nu_initial.fluid).detach()
        self.optimization_interval = float(self.particle.optimization_interval)
        self.next_optimization_time = self.optimization_interval
        self.optimization_step = 0

        # load teacher and initilize log
        self.teacher_u, self.sensor_component_mask = self.load_centerline_teacher()
        self.particle.lid_velocity = self.lid_velocity_param.item()
        self.particle.identified_Re = (self.lid_velocity_param*self.cavity_length/self.reference_nu).item()
        self.particle.inverse_loss = float("nan")

        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        self.calculation_start_time = perf_counter()

    def step(self):
        self.particle.start_step(velocity="u")
        optimize = self.next_optimization_time <= self.particle.total_time + self.particle.eta < self.particle.end_time

        # simulation
        with torch.set_grad_enabled(optimize):
            loss = self._run_simulation(calculate_loss=optimize)

        # optimization
        if optimize:
            self._run_optimization(loss)
            self.optimization_step += 1
            self.next_optimization_time += self.optimization_interval

        self.particle.end_step()
        if self.particle.total_time + self.particle.eta >= self.particle.end_time:
            if str(self.device).startswith("cuda"):
                torch.cuda.synchronize()
            calculation_time = perf_counter() - self.calculation_start_time
            simulation_steps = self.particle.current_step
            save_csv_from_value(
                self.particle,
                ["calculation_time", "simulation_steps", "time_per_step"],
                [calculation_time, simulation_steps, calculation_time/simulation_steps],
                "calculation_time",
            )

    def _run_simulation(self, calculate_loss):
        with torch.no_grad():
            NeighborSearch.update_bucket(self.particle)
            NeighborSearch.update_neighbor(self.particle, source="sensor", target="all")
            NeighborSearch.update_neighbor(self.particle, source="fluid", target="all")
            NeighborSearch.update_neighbor(self.particle, source="VM", target="fluid")

            self.func_op = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")
            self.BC = BoundaryConditions(self.particle, x2y="VM2fluid", density="rho", mass="m")

        # lid velocity
        boundary_velocity = torch.zeros_like(self.particle.u.wall)
        boundary_velocity[self.particle.xyz.wall[:, 1] >= self.particle.lid_y, 0] = self.lid_velocity_param
        self.particle.u.wall = self.BC.non_slip("u", boundary_velocity=boundary_velocity)

        # main calculation
        self.update_density()
        self.update_velocity()

        # cal loss
        loss = self.cal_loss() if calculate_loss else None

        with torch.no_grad():
            xyz_pde = TimeIntegration.Euler(self.particle.xyz.fluid, self.particle.u.fluid, self.particle.dt)

            delta_r_ops = self.func_op.optimized_particle_shifting()
            delta_r_dps = self.func_op.density_based_particle_shifting("rho_SPH")
            self.particle.xyz.fluid = xyz_pde + delta_r_ops + delta_r_dps

            # preventing boundary penetration
            self.BC.preventing_boundary_penetration("u", "normal_vector")

        return loss

    def update_density(self):
        # SPH interpolration
        rho_SPH = self.func_op.SPH_interpolation("rho")
        self.particle.rho_SPH.fluid = rho_SPH*(self.rho0/self.rho0_SPH)

        # continuity equation
        rho = self.particle.rho.fluid
        div_u = self.func_op.divergence("u")
        density_diffusion = self.func_op.density_diffusion()
        self.particle.rho.fluid = TimeIntegration.Euler(rho, (-rho*div_u + density_diffusion), self.particle.dt)

    def update_velocity(self):
        # viscosity term
        lap_u = self.func_op.laplacian("u")
        self.particle.force_viscosity.fluid = self.particle.nu_initial.fluid*lap_u

        # cal pressure
        self.particle.p.fluid = self.func_op.solve_Tait_equation("rho_initial")

        # Neumann BC
        f_viscous_VM = self.BC.SPH_interpolation("force_viscosity", normalization=True)
        normal_vector = self.particle.normal_vector.VM
        value_Neumann = self.particle.rho_initial.VM*torch.sum(f_viscous_VM*normal_vector, dim=1, keepdim=True)
        self.particle.p.wall = self.BC.Neumann("p", "dist_wall", value_Neumann)

        # pressure gradient term
        grad_p = self.func_op.gradient("p")
        f_p = -grad_p/self.particle.rho.fluid

        # update velocity
        force = self.particle.force_viscosity.fluid + f_p
        self.particle.u.fluid = TimeIntegration.Euler(self.particle.u.fluid, force, self.particle.dt)

    def cal_loss(self):
        func_op_sensor = FunctionsAndOperators(self.particle, x2y="sensor2all", density="rho", mass="m")
        predicted_velocity = func_op_sensor.SPH_interpolation("u", normalization=True)
        velocity_error = (predicted_velocity - self.teacher_u)*self.sensor_component_mask
        return torch.sum(velocity_error**2)/(torch.sum(self.sensor_component_mask) + self.particle.eta)


    def _run_optimization(self, loss):
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.particle.lid_velocity = self.lid_velocity_param.item()
        self.particle.identified_Re = (self.lid_velocity_param*self.cavity_length/self.reference_nu).item()
        self.particle.inverse_loss = loss.item()
        save_csv_from_value(
            self.particle,
            ["optimization_step", "lid_velocity", "Re", "loss"],
            [self.optimization_step, self.particle.lid_velocity, self.particle.identified_Re, self.particle.inverse_loss],
            "identified_Re_timeseries",
        )

    def load_centerline_teacher(self):
        target_Re = int(self.particle.target_Re)
        target_lid_velocity = target_Re*self.reference_nu/self.cavity_length
        target_re_key = f"Re_{target_Re}"
        target_centerline_velocities = []
        for path in [self.particle.vertical_centerline_path, self.particle.horizontal_centerline_path]:
            with open(os.path.abspath(path), newline="") as csv_file:
                reader = csv.DictReader(csv_file)
                target_centerline_velocities.append(torch.as_tensor([float(row[target_re_key]) for row in reader], dtype=self.dtype, device=self.device))

        target_vertical_u, target_horizontal_v = target_centerline_velocities
        num_vertical_sensor = target_vertical_u.shape[0]
        sensor_xyz = self.particle.xyz.sensor
        component_mask = torch.zeros_like(sensor_xyz)
        component_mask[:num_vertical_sensor, 0] = 1.0
        component_mask[num_vertical_sensor:, 1] = 1.0

        teacher_u = torch.zeros_like(sensor_xyz)
        teacher_u[:num_vertical_sensor, 0] = target_vertical_u*target_lid_velocity
        teacher_u[num_vertical_sensor:, 1] = target_horizontal_v*target_lid_velocity
        return teacher_u, component_mask
