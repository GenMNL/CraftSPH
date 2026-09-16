import torch
from craft_sph.neighbor_search import NeighborSearch
from craft_sph.functions_and_operators import FunctionsAndOperators
from craft_sph.boundary_conditions import BoundaryConditions
from craft_sph.boundary_conditions_linear_equation import BoundaryConditionsLinearEquation
from craft_sph.time_integration import TimeIntegration
from craft_sph.save import save_csv_from_value

class Solver():
    def __init__(self, particle):
        self.particle = particle
        self.x2y = particle.neighbor

        # inlet velocity
        self.diameter = 2.0e-2
        nu = self.particle.nu_initial.fluid[0, 0]
        self.inlet_u = self.particle.reynolds_number*nu/self.diameter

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
        NeighborSearch.update_neighbor(self.particle, source="VM", target="moving")
        NeighborSearch.update_neighbor(self.particle, source="open", target="fluid")
        NeighborSearch.extract_neighbor_subset(self.particle, "VM2moving", source="VM", target="fluid")
        NeighborSearch.extract_neighbor_subset(self.particle, "VM2moving", source="VM_side", target="moving")
        NeighborSearch.extract_neighbor_subset(self.particle, "VM2moving", source="VM_cylinder", target="moving")

        # prepare class instance
        self.func_op   = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")
        self.BC        = BoundaryConditions(self.particle, x2y="VM2fluid", density="rho", mass="m")
        self.BC_side_u = BoundaryConditions(self.particle, x2y="VM_side2moving", density="rho", mass="m")
        self.BC_cyl_u  = BoundaryConditions(self.particle, x2y="VM_cylinder2moving", density="rho", mass="m")
        self.BC_open   = BoundaryConditions(self.particle, x2y="open2fluid", density="rho", mass="m")
        self.BCLE      = BoundaryConditionsLinearEquation(self.particle, x2y="VM2fluid", density="rho", mass="m")
        self.BCLE_open = BoundaryConditionsLinearEquation(self.particle, x2y="open2fluid", density="rho", mass="m")

        # apply wall B.C.: free-slip on side walls and non-slip on the cylinder
        self.particle.u.wall_side = self.BC_side_u.slip("u", "normal_vector")
        self.particle.u.wall_cylinder = self.BC_cyl_u.non_slip("u")

        # update velocity and pressure
        self.prediction_step()
        self.solver_pressure_Poisson_equation()
        self.correction_step()

        # cal and save Cd, Cl and vorticity
        self.cal_Cd_and_Cl()
        self.particle.vorticity.fluid = self.func_op.rotation("u")

        # time integration
        self.particle.xyz.moving = TimeIntegration.Euler(self.particle.xyz.moving, self.particle.u.moving, self.particle.dt)

        # particle shifting
        delta_r_ops = self.func_op.optimized_particle_shifting()
        self.particle.xyz.fluid = self.particle.xyz.fluid + delta_r_ops

        # preventing wall passing
        self.BC.preventing_boundary_penetration("u", "normal_vector")

        # open boundary particle update
        BoundaryConditions.inlet(self.particle, inlet="inlet", target="fluid", inlet_surface=[[-0.1, -0.2], [-0.1, 0.2]], direction=[1.0, 0.0])
        BoundaryConditions.outlet(self.particle, outlet="outlet", source="fluid", outlet_surface=[[0.4, -0.2], [0.4, 0.2]], direction=[1.0, 0.0])
        self.particle.u.inlet = self.inlet_velocity()

        # end step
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
        self.particle.u_ast.wall_side = self.BC_side_u.slip("u_ast", "normal_vector")
        self.particle.u_ast.wall_cylinder = self.BC_cyl_u.non_slip("u_ast")

    def solver_pressure_Poisson_equation(self):
        A_matrix, A_matrix_boundary = self.func_op.laplacian_matrix()

        # source term
        u_ast_divergence = self.func_op.divergence("u_ast") # (N, 1)
        b_vector = self.particle.rho_initial.fluid*u_ast_divergence/self.particle.dt

        # Neumann B.C. on solid walls
        f_viscous_VM = self.BCLE.SPH_interpolation("force_viscosity", normalization=True)
        normal_vector = self.particle.normal_vector.VM
        self.value_Neumann = self.particle.rho_initial.VM*torch.sum(f_viscous_VM*normal_vector, dim=1, keepdim=True)
        # for side wall and cylinder
        A_matrix, b_vector = self.BCLE.Neumann_boundary(
            A_matrix, A_matrix_boundary, b_vector, "wall",
            value=self.value_Neumann, distance_from_boundary="dist_wall"
        )
        # fo open boundary
        A_matrix, b_vector = self.BCLE_open.Neumann_boundary(
            A_matrix, A_matrix_boundary, b_vector, "open",
            value=0.0, distance_from_boundary="rho"
        )

        # solve pressure Poisson equation
        self.particle.p.fluid = self.func_op.solve_linear_equation(A_matrix, b_vector, x=self.particle.p.fluid)

        # shift by reference pressure
        xyz_max = torch.max(self.particle.xyz.fluid, dim=0).values
        reference_xyz = xyz_max - self.particle.kernel_radius
        self.particle.set_xyz_mask("pressure_reference", "fluid", center=reference_xyz, radius=self.particle.kernel_radius)
        self.particle.p.fluid = self.func_op.shift_field_to_reference("p", 0.0, ["pressure_reference"])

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
        ux = torch.full_like(self.particle.xyz.inlet[:, 0:1], self.inlet_u)
        uy = torch.zeros_like(ux)
        return torch.cat([ux, uy], dim=1)

    def cal_Cd_and_Cl(self):
        # pressure force
        surface = (self.particle.dist_wall.VM_cylinder <= self.particle.particle_spacing)[:, 0]
        p_cylinder = self.BC_cyl_u.SPH_interpolation("p", normalization=True)
        normal_vector = self.particle.normal_vector.VM_cylinder
        dS = torch.pi*self.diameter/torch.sum(surface)
        F_pressure = p_cylinder[surface]*normal_vector[surface]*dS
        F_pressure = torch.sum(F_pressure, dim=0)

        # viscous force
        F_viscosity = self.BC_cyl_u.SPH_interpolation("force_viscosity", normalization=True)
        R = 0.5*self.diameter
        thickness = torch.max(self.particle.dist_wall.VM_cylinder)
        dA = torch.pi*(R**2 - (R - thickness)**2)/self.particle.num.VM_cylinder
        F_viscosity = self.particle.rho_initial.VM_cylinder*F_viscosity*dA
        F_viscosity = torch.sum(F_viscosity, dim=0)

        # cal Cd and Cl
        F = F_pressure + F_viscosity
        coefficient = 0.5*self.particle.rho_initial.fluid[0, 0]*(self.inlet_u**2)*self.diameter
        Cd = F[0]/coefficient
        Cl = F[1]/coefficient

        # save
        save_csv_from_value(self.particle, ["Cd", "Cl"], [Cd, Cl], "force_coefficient")
