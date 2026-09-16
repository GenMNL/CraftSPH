import torch
import math
from types import SimpleNamespace
from craft_sph.neighbor_search import NeighborSearch
from craft_sph.functions_and_operators import FunctionsAndOperators
from craft_sph.boundary_conditions import BoundaryConditions
from craft_sph.boundary_conditions_linear_equation import BoundaryConditionsLinearEquation
from craft_sph.time_integration import TimeIntegration
import time

class Solver():
    def __init__(self, particle):
        self.particle = particle
        self.x2y = particle.neighbor
        self.device = particle.device
        self.dtype = particle.dtype

    def step(self):
        with torch.no_grad():
            self._step()

    def _step(self):
        # start step
        self.particle.start_step()

        if self.particle.current_step == 1:
            self.initialization()

        # neighbor search
        NeighborSearch.update_neighbor(self.particle, source="fluid", target="all")
        NeighborSearch.update_neighbor(self.particle, source="VM", target="fluid")

        # prepare class instance
        self.func_op = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")
        self.BC = BoundaryConditions(self.particle, x2y="VM2fluid", density="rho", mass="m")
        self.BCLE = BoundaryConditionsLinearEquation(self.particle, x2y="VM2fluid", density="rho", mass="m")

        # density and bias vector used for free-surface detection
        self.cal_density()
        self.BC.detect_free_surface(self.func_op, "rho_SPH")

        # remove splash from neighbor
        NeighborSearch.exclude_target_from_neighbor(self.particle, "fluid2all", "splash")

        # renew class instance
        self.func_op.reset_information("fluid2all_without_splash")
        self.func_op_for_stabilization = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")

        # cal density used for caluculation step
        self.cal_density()

        # apply non-slip B.C.
        self.particle.u.wall = self.BC.slip_and_non_slip_hybrid("u", "normal_vector")

        # update velocity and pressure
        self.prediction_step() # prediction step
        self.correction_step() # correction step

        # velocity clipping
        u_norm = torch.linalg.norm(self.particle.u.fluid, dim=1, keepdim=True)
        scale = torch.clamp(3.0/(u_norm + self.particle.eta), max=1.0)
        self.particle.u.fluid = scale*self.particle.u.fluid

        # time integration
        self.particle.xyz.fluid = TimeIntegration.Euler(self.particle.xyz.fluid, self.particle.u.fluid, self.particle.dt)

        # shifting by OPS
        delta_r = self.func_op.optimized_particle_shifting()
        self.particle.delta_r_ops.fluid = delta_r
        self.particle.xyz.fluid = self.particle.xyz.fluid + delta_r
        delta_r = self.func_op.density_based_particle_shifting("rho_SPH")
        self.particle.xyz.fluid = self.particle.xyz.fluid + delta_r

        # end step
        self.particle.end_step()

    def cal_density(self):
        rho_SPH = self.func_op.SPH_interpolation("rho")
        self.particle.rho_SPH.fluid = rho_SPH*(self.rho0/self.rho0_SPH)

        # interpolate to wall
        rho_VM = self.BC.SPH_interpolation("rho", normalization=False)
        mask = rho_VM > 0.15*self.particle.rho_initial.VM

        # mass of wall
        self.particle.m.wall[mask] = self.particle.m_initial.wall[mask]
        self.particle.m.wall[~mask] = torch.zeros_like(self.particle.m_initial.wall)[~mask]

        # rho_VM = self.BC.SPH_interpolation(self.particle.rho, normalization=True)
        self.particle.rho_SPH.wall[mask] = self.particle.rho_initial.wall[mask]
        self.particle.rho_SPH.wall[~mask] = torch.zeros_like(self.particle.rho_initial.wall)[~mask]

    def prediction_step(self):
        # viscousity force
        lap_u = self.func_op.laplacian("u") # (N, C)

        # cal vortex viscosity
        nu_T = self.func_op.vortex_viscosity("u")
        nu = self.particle.nu_initial.fluid + nu_T

        # visousity force
        self.particle.force_viscosity.fluid = nu*lap_u
        self.particle.force_viscosity.fluid = self.func_op.masked_fill("force_viscosity", 0.0, ["splash", "sub_splash"])

        # sloshing force
        omega = 2*math.pi/self.particle.T
        f_sloshing = self.particle.A*(omega**2)*math.sin(omega*self.particle.total_time)
        f_sloshing = torch.tensor([[f_sloshing, 0]], dtype=self.dtype, device=self.device)

        # external force
        f_external_fluid = torch.tensor([[0, -9.81]], dtype=self.dtype, device=self.device)
        f_external_wall  = torch.zeros_like(self.particle.u.wall,  dtype=self.dtype, device=self.device)

        # cal tentative velocity
        self.particle.u_ast.fluid = TimeIntegration.Euler(
            self.particle.u.fluid,
            (self.particle.force_viscosity.fluid + f_external_fluid + f_sloshing),
            self.particle.dt
        ) # (N, C)

        # tentative velocity of wall particle
        self.particle.u_ast.wall = TimeIntegration.Euler(
            torch.zeros_like(self.particle.u.wall, dtype=self.dtype, device=self.device),
            f_external_wall,
            self.particle.dt
        )

    def correction_step(self):
        # cal pressure
        self.solver_pressure_Poisson_equation()

        # Boundary condition
        self.particle.p.wall = self.BC.Neumann("p", "dist_wall", 0.0)

        # cal symmetric pressure force
        self.particle.force_pressure.fluid = self.func_op.symmetric_pressure_force("p")
        self.particle.force_pressure.fluid = self.func_op.masked_fill("force_pressure", 0.0, ["splash", "sub_splash"])

        # particle shifiting by DS
        self.particle.force_pressure.fluid = self.func_op_for_stabilization.dynamic_stabilizer("force_pressure")

        # update velocity
        self.particle.u.fluid = TimeIntegration.Euler(
            self.particle.u_ast.fluid,
            self.particle.force_pressure.fluid,
            self.particle.dt
        )

    def solver_pressure_Poisson_equation(self):
        alpha = 0.005
        mask_Dirichlet = ~self.particle.inter.fluid
        A_matrix, _ = self.func_op.laplacian_matrix()

        density_SPH = getattr(self.particle, "rho_SPH")
        density_initial = getattr(self.particle, "rho_initial")

        # source term
        rho_initial = getattr(density_initial, self.func_op.x2y.source)
        u_ast_divergence = self.func_op.divergence("u_ast") # (N, 1)
        b_vector = rho_initial*u_ast_divergence/self.particle.dt

        # stabilization term
        rho_SPH = getattr(density_SPH, self.func_op.x2y.source)
        stabilization_term = alpha*(rho_initial - rho_SPH)/(self.particle.dt**2)

        # update b_vector
        b_vector = b_vector + stabilization_term

        # boundary condition
        A_matrix, b_vector = self.BCLE.Dirichlet_source(A_matrix, b_vector, mask_Dirichlet)

        # solve pressure Poisson equation
        self.particle.p.fluid = self.func_op.solve_linear_equation(A_matrix, b_vector) # (N, 1)
        self.particle.p.fluid = torch.clamp(self.particle.p.fluid, min=0.0)

    def cal_sensor_p(self, sensors_xyz):
        # neighbor search
        s_xyz = sensors_xyz[..., None]
        all_xyz = self.particle.xyz.all[..., None].permute(2, 1, 0)

        rd_Sensor2All = s_xyz - all_xyz
        l2_Sensor2All  = torch.sqrt(torch.sum(rd_Sensor2All**2, dim=1, keepdim=True))
        dummy_unique_mask = torch.zeros(l2_Sensor2All.shape, dtype=bool, device=self.device)

        # cal weight function
        sensor2all = SimpleNamespace(l2_r_ij=l2_Sensor2All, unique_mask=dummy_unique_mask)
        qs_Sensor2All = self.func_op.kernel_function.W_ij(sensor2all)

        # SPH interpolation
        p_mat = self.particle.p.all[..., None].permute(2, 1, 0).repeat(sensors_xyz.shape[0], 1, 1)
        volume = (self.particle.m.all/self.particle.rho_initial.all).permute(1, 0)
        sensors_p = p_mat*qs_Sensor2All*volume # (NUM_SENSOR, 1, NUM_ALL)

        sensors_p = torch.sum(sensors_p, dim=2) # (N, 1)
        sensors_p = torch.flatten(sensors_p)

        return sensors_p

    def initialization(self):
        # initial neighbor search
        NeighborSearch.update_neighbor(self.particle, source="fluid", target="all")

        # cal numerical initial density
        func_op = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")
        rho0_SPH = func_op.SPH_interpolation("rho")
        self.rho0_SPH = float(torch.mode(rho0_SPH, dim=0)[0])

        # rho0
        self.rho0 = float(torch.mode(self.particle.rho.fluid, dim=0)[0])
