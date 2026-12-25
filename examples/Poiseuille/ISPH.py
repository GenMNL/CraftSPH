import torch
from craft_sph.neighbor_search import NeighborSearch
from craft_sph.functions_and_operators import FunctionsAndOperators
from craft_sph.boundary_conditions import BoundaryConditions
from craft_sph.boundary_conditions_linear_equation import BoundaryConditionsLinearEquation
from craft_sph.time_integration import TimeIntegration
from craft_sph.save import save_csv_from_obj

class Solver():
    def __init__(self, particle):
        self.particle = particle
        self.x2y = particle.neighbor
        self.device = particle.device
        self.dtype = particle.dtype
        self.inlet_surface = [[0.0, 0.0], [0.0, 0.2]]
        self.outlet_surface = [[1.0, 0.0], [1.0, 0.2]]

    def step(self):
        with torch.no_grad():
            self._step()

    def _step(self):
        # start step
        self.particle.start_step()

        # open BC
        self.particle.u.inlet = self.inlet_velocity()

        # neghbor search
        NeighborSearch.update_neighbor(self.particle, source="fluid", target="all")
        NeighborSearch.update_neighbor(self.particle, source="VM", target="fluid")
        NeighborSearch.update_neighbor(self.particle, source="VM", target="moving")
        NeighborSearch.update_neighbor(self.particle, source="open", target="fluid")

        # prepare class instance
        self.func_op   = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")
        self.BC        = BoundaryConditions(self.particle, x2y="VM2fluid", density="rho", mass="m")
        self.BC_u      = BoundaryConditions(self.particle, x2y="VM2moving", density="rho", mass="m")
        self.BC_open   = BoundaryConditions(self.particle, x2y="open2fluid", density="rho", mass="m")
        self.BCLE      = BoundaryConditionsLinearEquation(self.particle, x2y="VM2fluid", density="rho", mass="m")
        self.BCLE_open = BoundaryConditionsLinearEquation(self.particle, x2y="open2fluid", density="rho", mass="m")

        # apply non-slip B.C.
        self.particle.u.wall = self.BC_u.non_slip("u")

        # update velocity and pressure
        self.prediction_step()
        self.solver_pressure_Poisson_equation()
        self.correction_step()

        # time integration
        self.particle.xyz.moving = TimeIntegration.Euler(self.particle.xyz.moving, self.particle.u.moving, self.particle.dt)

        # particle shifting
        NeighborSearch.update_bucket(self.particle)
        NeighborSearch.update_neighbor(self.particle, source="fluid", target="all")
        if self.particle.operator == "classical_sph":
            NeighborSearch.update_neighbor(self.particle, source="VM", target="fluid")
            self.BC.reset_information("VM2fluid")
        func_op_shift = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")
        delta_r_ops = func_op_shift.optimized_particle_shifting()
        self.particle.xyz.fluid = self.particle.xyz.fluid + delta_r_ops
        func_op_shift.advect_fields_by_particle_shifting(delta_r_ops, ["u", "p"])

        # preventing wall passing after particle movement and shifting
        if self.particle.operator == "classical_sph":
            self.BC.preventing_boundary_penetration("u", "normal_vector")

        # open boundary particle update
        BoundaryConditions.inlet(self.particle, inlet="inlet", target="fluid", inlet_surface=self.inlet_surface, direction=[1.0, 0.0])
        BoundaryConditions.outlet(self.particle, outlet="outlet", source="fluid", outlet_surface=self.outlet_surface, direction=[1.0, 0.0])
        self.particle.u.inlet = self.inlet_velocity()

        # end step
        self.cal_theoretical_u()
        self.cal_and_save_sensor_u()
        self.particle.end_step()

    def prediction_step(self):
        # viscousity force
        lap_u = self.func_op.laplacian("u") # (N, C)

        # visousity force
        self.particle.force_viscosity.fluid = self.particle.nu_initial.fluid*lap_u

        # cal tentative velocity
        self.particle.u_ast.fluid = TimeIntegration.Euler(self.particle.u.fluid, self.particle.force_viscosity.fluid, self.particle.dt)

        # tentative velocity of open and wall boundary particles for divergence evaluation
        self.particle.u_ast.inlet = self.particle.u.inlet.clone()
        self.particle.u_ast.outlet = self.particle.u.outlet.clone()
        self.particle.u_ast.wall = self.BC_u.non_slip("u_ast")

    def solver_pressure_Poisson_equation(self):
        A_matrix, A_matrix_boundary = self.func_op.laplacian_matrix()

        # source term
        u_ast_divergence = self.func_op.divergence("u_ast") # (N, 1)
        b_vector = self.particle.rho_initial.fluid*u_ast_divergence/self.particle.dt

        # Neumann B.C. on solid walls
        f_viscous_VM = self.BCLE.SPH_interpolation("force_viscosity", normalization=True)
        normal_vector = self.particle.normal_vector.VM
        self.value_Neumann = self.particle.rho_initial.VM*torch.sum(f_viscous_VM*normal_vector, dim=1, keepdim=True)
        A_matrix, b_vector = self.BCLE.Neumann_boundary(
            A_matrix, A_matrix_boundary, b_vector, "wall",
            value=self.value_Neumann, distance_from_boundary="dist_wall"
        )
        A_matrix, b_vector = self.BCLE_open.Neumann_boundary(
            A_matrix, A_matrix_boundary, b_vector, "open",
            value=0.0, distance_from_boundary="rho"
        )

        # solve pressure Poisson equation
        self.particle.p.fluid = self.func_op.solve_linear_equation(A_matrix, b_vector)
        self.particle.p.fluid = self.func_op.shift_field_to_reference("p", 0.0)
        if self.particle.operator == "classical_sph":
            self.particle.p.fluid = torch.clamp(self.particle.p.fluid, min=0.0)

    def correction_step(self):
        # apply wall B.C.
        self.particle.p.wall = self.BC.Neumann("p", "dist_wall", self.value_Neumann)
        self.particle.p.open = self.BC_open.Neumann("p", "rho", 0.0)

        # cal gradient of pressure
        grad_p = self.func_op.gradient("p")
        f_p = -grad_p/self.particle.rho_initial.fluid

        # update velocity
        self.particle.u.fluid = TimeIntegration.Euler(self.particle.u_ast.fluid, f_p, self.particle.dt)

    def inlet_velocity(self):
        height = self.inlet_surface[1][1] - self.inlet_surface[0][1]
        y = self.particle.xyz.inlet[:, 1:2] - self.inlet_surface[0][1]
        ux = 4.0*y*(height - y)/(height**2 + self.particle.eta)
        uy = torch.zeros_like(ux)
        return torch.cat([ux, uy], dim=1)

    def cal_theoretical_u(self):
        height = self.inlet_surface[1][1] - self.inlet_surface[0][1]
        y = self.particle.xyz.fluid[:, 1:2] - self.inlet_surface[0][1]
        ux = 4.0*y*(height - y)/height**2  # U_max = 1, as in inlet_velocity.
        self.particle.u_theoretical.fluid = torch.cat([ux, torch.zeros_like(ux)], dim=1)

    def cal_and_save_sensor_u(self):
        if (self.particle.total_time + 1e-9) % self.particle.save_interval > 1e-8:
            return

        # wall velocity
        NeighborSearch.update_bucket(self.particle)
        NeighborSearch.update_neighbor(self.particle, source="VM", target="moving")
        self.BC_u.reset_information("VM2moving")
        self.particle.u.wall = self.BC_u.non_slip("u")

        # cal sensor
        NeighborSearch.update_neighbor(self.particle, source="sensor", target="all")
        func_op_sensor = FunctionsAndOperators(self.particle, x2y="sensor2all", density="rho", mass="m")
        self.particle.u.sensor = func_op_sensor.SPH_interpolation("u", normalization=True)

        # save sensor
        header = [f"y={y:.6g}" for y in self.particle.xyz.sensor[:, 1].tolist()]
        save_csv_from_obj(self.particle, header, "sensor", "u")
