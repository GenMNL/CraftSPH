"""Independent Rising Bubble Case 1 WCSPH solver with hydrostatic initialization.

The interface, surface tension, walls, shifting, and benchmark quantities use
the same algorithms as ISPH_case1.py. Density evolution and Tait pressure are
WCSPH-specific.
"""

import torch
from scipy.spatial import Delaunay
from craft_sph.neighbor_search import NeighborSearch
from craft_sph.functions_and_operators import FunctionsAndOperators
from craft_sph.boundary_conditions import BoundaryConditions
from craft_sph.time_integration import TimeIntegration
from craft_sph.save import save_csv_from_value


class Solver():
    def __init__(self, particle):
        self.particle = particle
        self.x2y = particle.neighbor
        self.device = particle.device
        self.dtype = particle.dtype

        # Common Case 1 gravity and sharp phase labels.
        self.gravity = torch.tensor([[0.0, -0.98]], dtype=self.dtype, device=self.device)
        self.particle.phase_sharp.bubble[:] = 1.0

        # WCSPH initial density from the hydrostatic pressure.
        if particle.sound_speed <= 0.0:
            raise ValueError("sound_speed must be positive")
        self.initialize_hydrostatic_density()

    def initialize_hydrostatic_density(self):
        # Hydrostatic pressure in the outer phase, with zero gauge at the top.
        particle = self.particle
        gravity = -float(self.gravity[0, 1])
        top_y = float(particle.domain_height)
        center_y = float(particle.initial_bubble_center_y)
        radius = float(particle.initial_bubble_radius)
        if gravity <= 0.0 or radius <= 0.0:
            raise ValueError("expected downward gravity and positive bubble radius")

        rho0_outer = particle.rho_initial.outer
        rho0_bubble = particle.rho_initial.bubble
        outer_y = particle.xyz.outer[:, 1:2]
        bubble_y = particle.xyz.bubble[:, 1:2]
        p_outer = rho0_outer * gravity * (top_y - outer_y)

        # Bubble pressure includes the 2D Laplace jump at its center height.
        p_bubble_center = rho0_outer[0, 0]*gravity*(top_y - center_y) + particle.surface_tension/radius
        p_bubble = p_bubble_center + rho0_bubble * gravity * (center_y - bubble_y)

        # Invert the same Tait equation used during time stepping.
        phase_values = (("outer", p_outer), ("bubble", p_bubble))
        for key, pressure in phase_values:
            rho0 = getattr(particle.rho_initial, key)
            density = rho0 * (1.0 + 7.0 * pressure / (rho0 * particle.sound_speed**2)).pow(1.0 / 7.0)
            getattr(particle.rho, key)[:] = density
            getattr(particle.p, key)[:] = pressure

    def step(self):
        with torch.no_grad():
            self._step()

    def _step(self):
        # start step
        self.particle.start_step()

        # neighbor search
        NeighborSearch.update_neighbor(self.particle, source="fluid", target="all")
        NeighborSearch.update_neighbor(self.particle, source="VM", target="fluid")
        NeighborSearch.update_neighbor(self.particle, source="VM_side", target="fluid")
        NeighborSearch.update_neighbor(self.particle, source="VM_top_bottom", target="fluid")

        # prepare class instance
        self.func_op = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")
        self.BC = BoundaryConditions(self.particle, x2y="VM2fluid", density="rho", mass="m")
        self.BC_side = BoundaryConditions(self.particle, x2y="VM_side2fluid", density="rho", mass="m")
        self.BC_top_bottom = BoundaryConditions(self.particle, x2y="VM_top_bottom2fluid", density="rho", mass="m")

        # physical properties and wall values
        self.cal_density_and_viscosity()

        # rebuild operators with the updated wall mass
        self.func_op = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")

        # benchmark boundary conditions: free slip on vertical walls, no slip on top/bottom walls
        self.particle.u.wall_side = self.BC_side.slip("u", "normal_vector")
        self.particle.u.wall_top_bottom = self.BC_top_bottom.non_slip("u")

        # update velocity and pressure
        self.surface_tension()
        self.prediction_step()
        self.solve_pressure()
        self.correction_step()

        # time integration
        self.particle.xyz.fluid = TimeIntegration.Euler(self.particle.xyz.fluid, self.particle.u.fluid, self.particle.dt)

        # shifting
        self.particle.xyz.fluid = self.particle.xyz.fluid + self.OPS()

        # end step
        self.save_quantities()
        self.particle.end_step()

    def cal_density_and_viscosity(self):
        # Interpolate the phase and viscosity, retaining the evolved fluid density.
        self.particle.phase.fluid = self.func_op.SPH_interpolation("phase_sharp", normalization=True)
        self.particle.nu.fluid = self.func_op.SPH_interpolation("nu_initial", normalization=True)

        # Interpolate wall properties from adjacent fluid particles.
        self.particle.rho.wall = self.BC.SPH_interpolation("rho", normalization=True)
        self.particle.nu.wall = self.BC.SPH_interpolation("nu", normalization=True)
        self.particle.m.wall = self.BC.SPH_interpolation("m", normalization=True)

        # Reciprocal density used by the shared operators.
        self.particle.rho_inverse.fluid = 1.0/(self.particle.rho.fluid + self.particle.eta)
        self.particle.rho_inverse.wall = 1.0/(self.particle.rho.wall + self.particle.eta)

    def surface_tension(self):
        # grad phase
        grad_phase = self.func_op.gradient("phase")

        # neighbor search for interface
        NeighborSearch.extract_neighbor_subset(self.particle, "fluid2all", source="bubble", target="outer")
        NeighborSearch.extract_neighbor_subset(self.particle, "fluid2all", source="outer", target="bubble")

        # cal interface
        interface_distance = 1.5*self.particle.particle_spacing
        self.particle.interface.bubble = torch.any((self.x2y.bubble2outer.l2_r_ij < interface_distance) & ~self.x2y.bubble2outer.unique_mask, dim=2)
        self.particle.interface.outer = torch.any((self.x2y.outer2bubble.l2_r_ij < interface_distance) & ~self.x2y.outer2bubble.unique_mask, dim=2)

        # cal interface normal for curvature
        self.grad_phase_norm = torch.linalg.vector_norm(grad_phase, dim=1, keepdim=True)
        self.particle.interface_normal.fluid = grad_phase/(self.grad_phase_norm + self.particle.eta)

        # cal curvature
        curvature = -self.func_op.divergence("interface_normal")

        # cal surface tension force
        force = self.particle.surface_tension*curvature*grad_phase/self.particle.rho.fluid
        self.particle.force_surface_tension.fluid = force

    def prediction_step(self):
        # WCSPH continuity equation before the shared viscous prediction.
        density = self.particle.rho.fluid
        divergence = self.func_op.divergence("u")
        self.particle.rho.fluid = TimeIntegration.Euler(density, -density*divergence, self.particle.dt)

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
        force = self.particle.force_viscosity.fluid + self.particle.force_surface_tension.fluid + self.gravity
        self.particle.u_ast.fluid = TimeIntegration.Euler(self.particle.u.fluid, force, self.particle.dt)

        # wall
        self.particle.u_ast.wall = torch.zeros_like(self.particle.u.wall, dtype=self.dtype, device=self.device)

    def solve_pressure(self):
        # Neumann wall value from the total force at virtual particles.
        f_viscosity_vm = self.BC.SPH_interpolation("force_viscosity", normalization=True)
        f_surface_tension_vm = self.BC.SPH_interpolation("force_surface_tension", normalization=True)
        f_vm = self.gravity + f_viscosity_vm + f_surface_tension_vm
        self.value_Neumann = self.particle.rho.VM*torch.sum(f_vm*self.particle.normal_vector.VM, dim=1, keepdim=True)

        # Tait equation uses the evolved density and the reference density.
        self.particle.p.fluid = self.func_op.solve_Tait_equation("rho_initial")

    def correction_step(self):
        # Apply wall pressure and its gradient to the tentative velocity.
        self.particle.p.wall = self.BC.Neumann("p", "dist_wall", value=self.value_Neumann)
        force_pressure = -self.func_op.gradient("p") / self.particle.rho.fluid
        self.particle.force_pressure.fluid = force_pressure
        self.particle.u.fluid = TimeIntegration.Euler(self.particle.u_ast.fluid, force_pressure, self.particle.dt)

    def OPS(self):
        # backup properties for bubble
        rho_bubble = self.particle.rho.bubble.clone()
        m_bubble = self.particle.m.bubble.clone()

        # set temporary properties for bubble
        self.particle.rho.bubble[:] = self.particle.rho.outer.mean()
        self.particle.m.bubble[:] = self.particle.m.outer.mean()

        # ops
        NeighborSearch.update_bucket(self.particle)
        NeighborSearch.update_neighbor(self.particle, source="fluid", target="all")
        func_op_shift = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho", mass="m")
        delta_r_ops = func_op_shift.optimized_particle_shifting()

        # shift
        delta_r = delta_r_ops
        func_op_shift.advect_fields_by_particle_shifting(delta_r, ["u", "p"])

        # restore properties for bubble
        self.particle.rho.bubble = rho_bubble
        self.particle.m.bubble = m_bubble

        return delta_r

    def save_quantities(self):
        # update interface at the final particle positions
        NeighborSearch.update_bucket(self.particle)
        NeighborSearch.update_neighbor(self.particle, source="fluid", target="all")
        NeighborSearch.extract_neighbor_subset(self.particle, "fluid2all", source="bubble", target="outer")
        NeighborSearch.extract_neighbor_subset(self.particle, "fluid2all", source="outer", target="bubble")

        # update the color function at the final particle positions
        func_op_output = FunctionsAndOperators(self.particle, x2y="fluid2all", density="rho_initial", mass="m")
        self.particle.phase.fluid = func_op_output.SPH_interpolation("phase_sharp", normalization=True)

        # cal interface
        interface_distance = 1.5*self.particle.particle_spacing
        bubble2outer = self.x2y.bubble2outer
        outer2bubble = self.x2y.outer2bubble
        bubble_outer_mask = (bubble2outer.l2_r_ij < interface_distance) & ~bubble2outer.unique_mask
        outer_bubble_mask = (outer2bubble.l2_r_ij < interface_distance) & ~outer2bubble.unique_mask
        self.particle.interface.bubble = torch.any(bubble_outer_mask, dim=2)
        self.particle.interface.outer = torch.any(outer_bubble_mask, dim=2)

        # cal area
        V_bubble = self.particle.m_initial.bubble/self.particle.rho_initial.bubble
        area = torch.sum(V_bubble)

        # cal center of mass
        center_of_mass = torch.sum(V_bubble*self.particle.xyz.bubble, dim=0, keepdim=True)/area

        # cal rise velocity
        rise_velocity = torch.sum(V_bubble*self.particle.u.bubble, dim=0, keepdim=True)/area

        # reconstruct the phase=0.5 contour and sum its line-segment lengths
        xyz = self.particle.xyz.fluid
        phase = self.particle.phase.fluid[:, 0]
        interface = (phase > 0.01) & (phase < 0.99)
        xyz = xyz[interface]
        phase = phase[interface]

        triangles = torch.as_tensor(Delaunay(xyz.detach().cpu().numpy()).simplices, dtype=torch.long, device=self.device)
        triangle_xyz = xyz[triangles]
        triangle_phase = phase[triangles]
        edges = torch.tensor([[0, 1], [1, 2], [2, 0]], device=self.device)
        edge_xyz = triangle_xyz[:, edges]
        edge_phase = triangle_phase[:, edges]

        crossing_edge = (edge_phase[:, :, 0] < 0.5) != (edge_phase[:, :, 1] < 0.5)
        edge_vector = edge_xyz[:, :, 1] - edge_xyz[:, :, 0]
        edge_length = torch.linalg.vector_norm(edge_vector, dim=2)
        contour_triangle = (crossing_edge.sum(dim=1) == 2) & (edge_length.amax(dim=1) <= self.particle.kernel_radius)

        ratio = (0.5 - edge_phase[:, :, 0]) / (edge_phase[:, :, 1] - edge_phase[:, :, 0] + self.particle.eta)
        intersection = edge_xyz[:, :, 0] + ratio[:, :, None]*edge_vector
        segments = intersection[contour_triangle][crossing_edge[contour_triangle]]
        segments = segments.reshape(-1, 2, self.particle.sim_dim)
        perimeter = torch.linalg.vector_norm(segments[:, 1] - segments[:, 0], dim=1).sum()
        circularity = 2.0*torch.sqrt(torch.pi*area)/perimeter

        # save csv
        save_csv_from_value(self.particle, ["area", "circularity", "center_of_mass_y", "rise_velocity"], [area, circularity, center_of_mass[0, 1], rise_velocity[0, 1]], "quantities")
