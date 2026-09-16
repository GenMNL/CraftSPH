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
        self.initialization()

    def step(self):
        with torch.no_grad():
            self._step()

    def _step(self):
        # start step
        self.particle.start_step()

        # neighbor search
        NeighborSearch.update_neighbor(self.particle, source="fluid", target="all")
        NeighborSearch.update_neighbor(self.particle, source="VM", target="fluid")

        # prepare class instance
        self.func_op = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")
        self.func_op_stabilization = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")
        self.BC = BoundaryConditions(self.particle, x2y="VM2fluid", density="rho", mass="m")
        self.BCLE = BoundaryConditionsLinearEquation(self.particle, x2y="VM2fluid", density="rho", mass="m")

        # density and bias vector used for free-surface detection
        self.cal_density()
        self.BC.detect_free_surface(self.func_op, "rho_SPH")

        # remove splash from neighbor and renew func_op class
        NeighborSearch.exclude_target_from_neighbor(self.particle, "fluid2all", "splash")
        self.func_op.reset_information("fluid2all_without_splash")

        # cal density used for caluculation step
        self.cal_density()

        # apply non-slip B.C.
        self.particle.u.wall = self.BC.slip_and_non_slip_hybrid("u", "normal_vector")

        # update velocity and pressure
        self.prediction_step() # prediction step
        self.solver_pressure_Poisson_equation() # solve PPE
        self.correction_step() # correction step
        self.cal_sensor_p() # save sensor

        # DPC
        u_dpc = self.func_op_stabilization.dynamic_particle_collision(collision=True, repulsion=False, velocity="u")
        self.particle.u.fluid = self.func_op_stabilization.masked_update("u", u_dpc, ["free_surface", "splash"])

        # XSPH
        u_xsph = self.func_op_stabilization.XSPH("u", epsilon=0.03)
        self.particle.u.fluid = self.func_op_stabilization.masked_update("u", u_xsph, ["free_surface", "splash"])

        # time integration
        xyz_pde = TimeIntegration.Euler(self.particle.xyz.fluid, self.particle.u.fluid, self.particle.dt)

        # particle shifting
        delta_r_ops = self.func_op.optimized_particle_shifting()
        delta_r_dps = self.func_op.density_based_particle_shifting("rho_SPH")
        self.particle.xyz.fluid = xyz_pde + delta_r_ops + delta_r_dps

        # preventing wall passing
        self.BC.preventing_boundary_penetration("u", "normal_vector")

        # end step
        self.particle.end_step()

    def cal_density(self):
        rho_SPH = self.func_op.SPH_interpolation("rho")
        self.particle.rho_SPH.fluid = rho_SPH*(self.particle.rho0_at_time0/self.particle.rho0_SPH_at_time0)

    def prediction_step(self):
        # viscousity force
        lap_u = self.func_op.laplacian("u") # (N, C)

        # cal vortex viscosity
        nu_T = self.func_op.vortex_viscosity("u")
        nu = self.particle.nu_initial.fluid + nu_T

        # visousity force
        self.particle.force_viscosity.fluid = nu*lap_u
        self.particle.force_viscosity.fluid = self.func_op.masked_fill("force_viscosity", 0.0, ["splash", "sub_splash"])

        # external force
        self.f_external = torch.tensor([[0, 0, -9.81]], dtype=self.particle.dtype, device=self.particle.device)

        # cal tentative velocity
        self.particle.u_ast.fluid = TimeIntegration.Euler(self.particle.u.fluid, (self.particle.force_viscosity.fluid + self.f_external), self.particle.dt) # (N, C)

        # tentative velocity of wall particle
        zeros = torch.zeros_like(self.particle.u.wall, dtype=self.particle.dtype, device=self.particle.device)
        self.particle.u_ast.wall = TimeIntegration.Euler(zeros, self.f_external, self.particle.dt)

    def solver_pressure_Poisson_equation(self):
        # A_matrix
        mask_Dirichlet = ~self.particle.inter.fluid
        A_matrix, A_matrix_boundary = self.func_op.laplacian_matrix()

        # b_vector
        density_initial = getattr(self.particle, "rho_initial")
        rho_initial = getattr(density_initial, self.func_op.x2y.source)
        u_ast_divergence = self.func_op.divergence("u_ast") # (N, 1)
        b_vector = rho_initial*u_ast_divergence/self.particle.dt

        # boundary condition
        f_viscous_VM = self.BCLE.SPH_interpolation("force_viscosity", normalization=True)
        value_Neumann = (self.f_external + f_viscous_VM)*self.particle.normal_vector.VM
        self.value_Neumann = self.particle.rho.VM*torch.sum(value_Neumann, dim=1, keepdim=True)
        A_matrix, b_vector = self.BCLE.Neumann_boundary(A_matrix, A_matrix_boundary, b_vector, "wall",
                                                          value=self.value_Neumann, distance_from_boundary="dist_wall")
        A_matrix, b_vector = self.BCLE.Dirichlet_source(A_matrix, b_vector, mask_Dirichlet)

        # solve pressure Poisson equation
        self.particle.p.fluid = self.func_op.solve_linear_equation(A_matrix, b_vector) # (N, 1)

    def correction_step(self):
        # Neumann boundary condition
        self.particle.p.wall = self.BC.Neumann("p", "dist_wall", self.value_Neumann)

        # cal gradient of pressure
        grad_p = self.func_op.gradient("p")
        self.particle.force_pressure.fluid = -grad_p/self.particle.rho_SPH.fluid
        self.particle.force_pressure.fluid = self.func_op.masked_fill("force_pressure", 0.0, ["splash", "sub_splash"])

        # ADS
        self.particle.force_pressure.fluid = self.func_op.advective_dynamic_stabilizer("force_pressure", "u")

        # update velocity
        self.particle.u.fluid = TimeIntegration.Euler(self.particle.u_ast.fluid, self.particle.force_pressure.fluid, self.particle.dt)

    def cal_sensor_p(self):
        # cal sensor value
        NeighborSearch.update_neighbor(self.particle, source="sensor", target="fluid")
        func_op_sensor = FunctionsAndOperators(self.particle, x2y="sensor2fluid", density="rho", mass="m")
        self.particle.p.sensor = func_op_sensor.SPH_interpolation("p", normalization=True)

        # save csv
        save_csv_from_obj(self.particle, ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"], "sensor", "p")

    def initialization(self):
        if hasattr(self.particle, "rho0_SPH_at_time0") and hasattr(self.particle, "rho0_at_time0"):
            return

        # initial neighbor search
        NeighborSearch.update_bucket(self.particle)
        NeighborSearch.update_neighbor(self.particle, source="fluid", target="all")

        # cal numerical initial density
        func_op = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")
        rho0_SPH = func_op.SPH_interpolation("rho")
        self.particle.rho0_SPH_at_time0 = float(torch.mode(rho0_SPH, dim=0)[0])

        # rho0
        self.particle.rho0_at_time0 = float(torch.mode(self.particle.rho.fluid, dim=0)[0])
