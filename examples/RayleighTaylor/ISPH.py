import torch
from craft_sph.neighbor_search import NeighborSearch
from craft_sph.functions_and_operators import FunctionsAndOperators
from craft_sph.boundary_conditions import BoundaryConditions
from craft_sph.boundary_conditions_linear_equation import BoundaryConditionsLinearEquation
from craft_sph.time_integration import TimeIntegration

class Solver():
    def __init__(self, particle):
        self.particle = particle
        self.x2y = particle.neighbor
        self.device = particle.device
        self.dtype = particle.dtype

        self.gravity = torch.tensor([[0.0, -9.8]], dtype=self.dtype, device=self.device)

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
        self.func_op = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho_initial", mass="m")
        self.BC = BoundaryConditions(self.particle, x2y="VM2fluid", density="rho_initial", mass="m")
        self.BCLE = BoundaryConditionsLinearEquation(self.particle, x2y="VM2fluid", density="rho_initial", mass="m")

        # physical properties and wall values
        self.cal_density_and_viscosity()

        # rebuild operators with the updated wall mass
        self.func_op = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho_initial", mass="m")

        # apply non-slip B.C.
        self.particle.u.wall = self.BC.slip_and_non_slip_hybrid("u", "normal_vector")

        # update velocity and pressure
        self.prediction_step()
        self.solver_pressure_Poisson_equation()
        self.correction_step()

        # time integration
        self.particle.xyz.fluid = TimeIntegration.Euler(self.particle.xyz.fluid, self.particle.u.fluid, self.particle.dt)

        # shifting
        self.particle.xyz.fluid = self.particle.xyz.fluid + self.OPS()

        # end step
        self.particle.end_step()

    def cal_density_and_viscosity(self):
        # interpolate fluid value (numerical diffusion)
        self.particle.rho.fluid = self.func_op.SPH_interpolation("rho_initial", normalization=True)
        self.particle.nu.fluid = self.func_op.SPH_interpolation("nu_initial", normalization=True)

        # interpolate wall value
        self.particle.rho.wall = self.BC.SPH_interpolation("rho", normalization=True)
        self.particle.nu.wall = self.BC.SPH_interpolation("nu", normalization=True)
        self.particle.m.wall = self.BC.SPH_interpolation("m", normalization=True)

        # rho inverse
        self.particle.rho_inverse.fluid = 1.0/(self.particle.rho.fluid + self.particle.eta)
        self.particle.rho_inverse.wall = 1.0/(self.particle.rho.wall + self.particle.eta)

    def prediction_step(self):
        # dynamic viscosity, including wall values for the gradient
        self.particle.mu.all = self.particle.rho.all*self.particle.nu.all
        grad_mu = self.func_op.gradient("mu")
        jac_u = self.func_op.jacobian("u")

        # viscous stress divergence with div(u) = 0
        strain_rate_twice = jac_u + jac_u.transpose(1, 2)
        viscosity_gradient_term = torch.sum(strain_rate_twice*grad_mu[:, None, :], dim=2)
        self.particle.force_viscosity.fluid = (
            self.particle.nu.fluid*self.func_op.laplacian("u")
            + viscosity_gradient_term/self.particle.rho.fluid
        )

        # cal tentative velocity
        force = self.particle.force_viscosity.fluid + self.gravity
        self.particle.u_ast.fluid = TimeIntegration.Euler(self.particle.u.fluid, force, self.particle.dt)

        # wall
        self.particle.u_ast.wall = torch.zeros_like(self.particle.u.wall, dtype=self.dtype, device=self.device)

    def solver_pressure_Poisson_equation(self):
        # create matrix
        A_matrix, A_matrix_boundary = self.variable_density_laplacian_matrix()

        # source term
        b_vector = self.func_op.divergence("u_ast")/self.particle.dt

        # value of Neumann BC
        f_viscosity_VM = self.BC.SPH_interpolation("force_viscosity", normalization=True)
        f_VM = self.gravity + f_viscosity_VM
        self.value_Neumann = self.particle.rho.VM*torch.sum(f_VM*self.particle.normal_vector.VM, dim=1, keepdim=True)

        # apply BC
        A_matrix, b_vector = self.BCLE.Neumann_boundary(
            A_matrix, A_matrix_boundary, b_vector, "wall",
            value=self.value_Neumann, distance_from_boundary="dist_wall",
        )

        # solve pressure Poisson equation
        self.particle.p.fluid = self.func_op.solve_linear_equation(A_matrix, b_vector, threshold=1e-5)
        self.particle.p.fluid = self.func_op.shift_field_to_reference("p", 0.0)

    def variable_density_laplacian_matrix(self):
        # laplacian matrix
        A_matrix, A_matrix_boundary = self.func_op.laplacian_matrix()

        # rho inverse matrix (diag)
        inverse_rho = self.particle.rho_inverse.fluid
        diag_indices = torch.arange(A_matrix.shape[0], device=self.device)
        diag_indices = torch.stack([diag_indices, diag_indices])
        inverse_rho_matrix = torch.sparse_coo_tensor(diag_indices, inverse_rho[:, 0], A_matrix.shape).coalesce()

        # 1/rho @ A_matrix
        A_matrix = torch.sparse.mm(inverse_rho_matrix, A_matrix).coalesce()
        A_matrix_boundary["matrix"] = torch.sparse.mm(inverse_rho_matrix, A_matrix_boundary["matrix"]).coalesce()

        # grad(1/rho)
        grad_inverse_rho = self.func_op.gradient("rho_inverse")

        # loop for gradient matrix
        for dim, (G_matrix, G_matrix_boundary) in enumerate(self.func_op.gradient_matrix()):
            # grad rho inverse_matrix (diag)
            grad_inverse_rho_matrix = torch.sparse_coo_tensor(diag_indices, grad_inverse_rho[:, dim], G_matrix.shape).coalesce()

            # 1/rho @ A_matrix + grad(1/rho) @ G_matrix
            A_matrix = A_matrix + torch.sparse.mm(grad_inverse_rho_matrix, G_matrix).coalesce()
            A_matrix_boundary["matrix"] = A_matrix_boundary["matrix"] + torch.sparse.mm(grad_inverse_rho_matrix, G_matrix_boundary["matrix"]).coalesce()

        return A_matrix.coalesce(), A_matrix_boundary

    def correction_step(self):
        # Neumann BC
        self.particle.p.wall = self.BC.Neumann("p", "dist_wall", value=self.value_Neumann)

        # cal gradient of pressure
        f_p = -self.func_op.gradient("p")/self.particle.rho.fluid

        # update velocity
        self.particle.u.fluid = TimeIntegration.Euler(self.particle.u_ast.fluid, f_p, self.particle.dt)

    def OPS(self):
        # backup properties for heavy fluid
        rho_heavy = self.particle.rho.heavy.clone()
        m_heavy = self.particle.m.heavy.clone()

        # set temporary uniform properties for shifting
        self.particle.rho.heavy[:] = self.particle.rho.light.mean()
        self.particle.m.heavy[:] = self.particle.m.light.mean()

        # ops
        NeighborSearch.update_bucket(self.particle)
        NeighborSearch.update_neighbor(self.particle, source="fluid", target="all")
        func_op_shift = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")
        delta_r = func_op_shift.optimized_particle_shifting()

        # advect fields with the particle shift
        func_op_shift.advect_fields_by_particle_shifting(delta_r, ["u", "p"])

        # restore properties for heavy fluid
        self.particle.rho.heavy = rho_heavy
        self.particle.m.heavy = m_heavy

        return delta_r
