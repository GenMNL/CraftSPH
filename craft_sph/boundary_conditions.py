import torch
from .functions_and_operators import FunctionsAndOperators
from .boundary.free_surface_detection import detect_free_surface_masks, surface_fitting
from .boundary.inlet import add_particle_to_inlet, export_particles_to_x
from .boundary.outlet import import_particles_to_outlet, remove_particles_from_outlet
from .boundary.preventing_boundary_penetration import cal_distance_from_boundary, cal_correction, remove_boundary_normal_velocity

class BoundaryConditions(FunctionsAndOperators):
    def __init__(self, particle, x2y:str, density:str, mass:str):
        super().__init__(particle, x2y, density, mass)
        self.particle = particle

    def reset_information(self, x2y:str):
        self.__init__(self.particle, x2y, self.key_rho, self.key_m)

    def non_slip(self, velocity:str, boundary_velocity=None):
        # interpolate physical value to virtual marker
        u_marker = self.SPH_interpolation(velocity, normalization=True)

        if boundary_velocity is None:
            boundary_velocity = torch.zeros_like(u_marker, dtype=self.dtype, device=self.device)
        else:
            boundary_velocity = boundary_velocity.to(dtype=self.dtype, device=self.device)

        u_wall = 2.0*boundary_velocity - u_marker

        return u_wall

    def slip(self, velocity:str, normal_vector:str):
        # variables
        normal_vector = getattr(self.particle, normal_vector)
        bnc = getattr(normal_vector, self.x2y.source)

        # interpolate physical value to virtual marker
        u_marker = self.SPH_interpolation(velocity, normalization=True)

        # diagonal component
        M_ij_1st_term = torch.eye(self.sim_dim, dtype=self.dtype, device=self.device)[None, :, :]

        # add component related to normal vector
        M_ij_2nd_term = torch.einsum('ni,nj->nij', (bnc, bnc))

        # mirror symmetry matrix
        M_ij = M_ij_1st_term - 2*M_ij_2nd_term

        u_wall = torch.einsum('ni,nij->ni', (u_marker, M_ij))

        return u_wall

    def slip_and_non_slip_hybrid(self, velocity:str, normal_vector:str, beta=0.8, boundary_velocity=None):
        non_slip_u = self.non_slip(velocity, boundary_velocity=boundary_velocity)
        slip_u = self.slip(velocity, normal_vector)

        u_wall = beta*slip_u + (1 - beta)*non_slip_u
        return u_wall

    def Neumann(self, phi:str, distance_from_boundary:str, value):
        distance_from_boundary = getattr(self.particle, distance_from_boundary)
        distance_from_boundary = getattr(distance_from_boundary, self.x2y.source)

        # interpolation
        phi_VM = self.SPH_interpolation(phi, normalization=True)
        phi_wall = phi_VM + value*distance_from_boundary

        return phi_wall

    def preventing_boundary_penetration(self, velocity:str, normal_vector:str):
        # variables
        u = getattr(self.particle, velocity)
        normal_vector = getattr(self.particle, normal_vector)
        xyz_target = getattr(self.particle.xyz, self.x2y.target)
        u_target = getattr(u, self.x2y.target)

        # cal distance from boundary
        distance_from_boundary, valid_mask, normal_boundary_i = cal_distance_from_boundary(self.particle, self.x2y, normal_vector, xyz_target)

        # Push back particles that have penetrated the boundary (only those with velocity in the direction of penetration)
        position_correction = cal_correction(self.particle, self.x2y, distance_from_boundary, valid_mask, normal_boundary_i)
        position_correction, u_target = remove_boundary_normal_velocity(self.particle, u_target, position_correction)

        # save
        setattr(self.particle.xyz, self.x2y.target, xyz_target - position_correction)
        setattr(u, self.x2y.target, u_target)

    def detect_free_surface(self, function_and_operator, density_SPH:str):
        particle = function_and_operator.particle
        x2y = function_and_operator.x2y

        # assert
        source_keys = particle.object_sets[x2y.source] if x2y.source in particle.object_sets else [x2y.source]
        target_keys = particle.object_sets[x2y.target] if x2y.target in particle.object_sets else [x2y.target]
        assert set(source_keys).issubset(target_keys), "free_surface_detection requires x2y.target to contain x2y.source."

        # cal bias vector and normal vector
        bias_vector, normal_vector = function_and_operator.bias_and_normal_vector(density_SPH)

        # variables (obj)
        density = function_and_operator.key_rho
        rho_SPH_obj = getattr(particle, density_SPH)
        rho_initial_obj = getattr(particle, f"{density}_initial")

        # variables (value)
        rho_SPH = getattr(rho_SPH_obj, x2y.source)
        rho_initial = getattr(rho_initial_obj, x2y.source)

        # main process
        detect_free_surface_masks(function_and_operator, particle, x2y, rho_SPH, rho_initial, bias_vector, normal_vector)

        # fit free-surface normal vector using fluid free-surface particles
        surface_fitting(function_and_operator, normal_vector)

    @staticmethod
    def inlet(particle, inlet:str, target:str, inlet_surface, direction, enable_supply=True):
        # add new particles to inlet
        if enable_supply:
            add_particle_to_inlet(particle, inlet, inlet_surface, direction)

        # export inlet particle to target particle
        export_particles_to_x(particle, inlet, target, inlet_surface, direction)

    @staticmethod
    def outlet(particle, outlet:str, source:str, outlet_surface, direction, enable_drain=True):
        # remove outlet particle
        remove_particles_from_outlet(particle, outlet, outlet_surface, direction)

        # import source particle to outlet
        if enable_drain:
            import_particles_to_outlet(particle, outlet, source, outlet_surface, direction)
