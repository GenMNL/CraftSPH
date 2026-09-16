import torch
from .kernel import KernelFunction
from .linear_solver.BiCGSTAB import BiCGSTAB
from .linear_solver.BiCGSAFE import BiCGSAFE
from .linear_solver.CG import CG
from .operators.classical_sph import ClassicalSPH
from .operators.csph import CSPH
from .operators.lssph import LSSPH
from .particle_shifting.dynamics_stabilization import dynamic_stabilizer as _dynamic_stabilizer
from .particle_shifting.advective_dynamic_stabilization import advective_dynamic_stabilizer as _advective_dynamic_stabilizer
from .particle_shifting.optimized_particle_shifting import optimized_particle_shifting as _optimized_particle_shifting
from .particle_shifting.density_based_particle_shifting import density_based_particle_shifting as _density_based_particle_shifting
from .particle_shifting.surface_fitting_sifting import surface_fitting_shifting as _surface_fitting_shifting
from .particle_shifting.dynamic_particle_collision import dynamic_particle_collision as _dynamic_particle_collision
from .particle_shifting.utils import advect_fields_by_shift, remove_splash_and_sub_splash_shift
from .particle_shifting.utils import shift_limit as _shift_limit
from .stabilization.xsph import xsph as _xsph
from .stabilization.vortex_viscosity import boundary_damping
from .stabilization.vortex_viscosity import vortex_viscosity as _vortex_viscosity
from .stabilization.artificial_viscosity import artificial_viscosity as _artificial_viscosity
from .stabilization.symmetric_pressure_force import symmetric_pressure_force as _symmetric_pressure_force
from .utils.field_utils import make_field_mask
from .utils.field_utils import shift_field_to_reference as _shift_field_to_reference

class FunctionsAndOperators(KernelFunction):
    def __init__(self, particle, x2y:str, density:str, mass:str):
        super().__init__(particle, density, mass)
        self.particle = particle
        self.x2y = getattr(particle.neighbor, x2y)
        self.key_rho = density
        self.key_m = mass

        # operator
        if particle.operator == "classical_sph":
            self.operator_function = ClassicalSPH(particle, self.x2y, density, mass)
        elif particle.operator == "csph":
            self.operator_function = CSPH(particle, self.x2y, density, mass)
        elif particle.operator == "lssph":
            self.operator_function = LSSPH(particle, self.x2y, density, mass)
        else:
            raise ValueError("Incorrect operator name.")

        # linear solver
        if particle.linear_solver == None:
            pass
        elif particle.linear_solver == "CG":
            self.linear_solver = CG(particle, particle.preconditioning)
        elif particle.linear_solver == "BiCGSTAB":
            self.linear_solver = BiCGSTAB(particle, particle.preconditioning)
        elif particle.linear_solver == "BiCGSAFE":
            self.linear_solver = BiCGSAFE(particle, particle.preconditioning)
        else:
            raise ValueError("Incorrect linear solver name.")

    def __getattr__(self, name):
        return getattr(self.particle, name)

    def reset_information(self, x2y:str):
        self.__init__(self.particle, x2y, self.key_rho, self.key_m)

    def gradient(self, phi:str):
        phi_value = getattr(getattr(self.particle, phi), self.x2y.source)
        assert phi_value.shape[1] == 1, "gradient is defined for scalar fields. Use jacobian for vector fields."
        return self.operator_function.gradient(phi)

    def jacobian(self, phi:str):
        return self.operator_function.jacobian(phi)

    def divergence(self, phi:str):
        return self.operator_function.divergence(phi)

    def rotation(self, phi:str):
        phi_value = getattr(getattr(self.particle, phi), self.x2y.source)
        assert phi_value.shape[1] == self.sim_dim, "rotation is defined for vector fields."
        return self.operator_function.rotation(phi)

    def hessian(self, phi:str):
        return self.operator_function.hessian(phi)

    def laplacian(self, phi:str):
        return self.operator_function.laplacian(phi)

    def gradient_matrix(self):
        return self.operator_function.gradient_matrix()

    def jacobian_matrix(self):
        return self.operator_function.jacobian_matrix()

    def divergence_matrix(self):
        return self.operator_function.divergence_matrix()

    def rotation_matrix(self):
        return self.operator_function.rotation_matrix()

    def hessian_matrix(self):
        return self.operator_function.hessian_matrix()

    def laplacian_matrix(self):
        return self.operator_function.laplacian_matrix()

    def SPH_interpolation(self, phi:str, normalization=False):
        return self.kernel_interpolation(self.x2y, phi, normalization=normalization)

    def solve_Tait_equation(self, density_initial:str, gamma=7):
        # variables
        rho_initial_obj = getattr(self.particle, density_initial)
        rho_initial = getattr(rho_initial_obj, self.x2y.source)
        rho = getattr(self.rho, self.x2y.source)

        # cal pressure by Tait's equation
        B = rho_initial*(self.sound_speed**2)/gamma
        p = B*((rho/rho_initial)**gamma - 1)
        return p

    def solve_linear_equation(self, A_matrix, b_vector, x=None, threshold=1e-6):
        # initial value
        if x is None:
            x = torch.zeros_like(b_vector)

        # solve linear equation
        return self.linear_solver.solve(A_matrix, b_vector, x, threshold=threshold)

    def bias_and_normal_vector(self, density_SPH:str):
        # variables
        density_SPH = getattr(self.particle, density_SPH)

        # cal V_j
        rho_SPH_j = getattr(density_SPH, self.x2y.target)[self.x2y.indices].permute(0, 2, 1)
        m_j = getattr(self.m, self.x2y.target)[self.x2y.indices].permute(0, 2, 1)
        V_j = m_j/(rho_SPH_j + self.eta)

        # cal bias vector and normal vector
        D1_W_ij = self.cal_D1_W_ij(self.x2y)
        bias_vector = torch.sum(V_j*D1_W_ij, dim=2)
        abs_bias_vector = torch.sqrt(torch.sum(bias_vector**2, dim=1, keepdim=True))
        normal_vector = -1*bias_vector/(abs_bias_vector + self.eta)

        return bias_vector, normal_vector

    def symmetric_pressure_force(self, pressure:str):
        # main flow
        return _symmetric_pressure_force(self.particle, self.operator_function, self.x2y, pressure)

    def vortex_viscosity(self, velocity:str, Cs=0.2, C_vedy=0.01, damping=True):
        # main flow
        nu_T = _vortex_viscosity(self.particle, self.operator_function, self.x2y, velocity, Cs)

        # damping
        if damping:
            f_damp = boundary_damping(self.particle, self.x2y)
            nu_T = (f_damp**2)*nu_T

        # max detemined from visvosity restriction
        max_value = C_vedy*self.h**2/self.dt
        return torch.clamp(nu_T, max=max_value)

    def XSPH(self, phi:str, epsilon=0.01):
        # main flow
        return _xsph(self.particle, self.operator_function, self.x2y, phi, epsilon)

    def artificial_viscosity(self, velocity:str, alpha=0.01, beta=0.0):
        # main flow
        return _artificial_viscosity(self.particle, self.operator_function, self.x2y, velocity, alpha, beta)

    def density_diffusion(self, delta=0.1):
        # laplacian of density
        lap_rho = self.laplacian(self.key_rho)

        # cal density diffusion
        D_i = delta*self.h*self.sound_speed*lap_rho
        return D_i

    def dynamic_stabilizer(self, pressure_force:str, alpha=0.2, shift_splash=False, shift_sub_splash=False):
        # main flow
        f_DS = _dynamic_stabilizer(self.particle, self.operator_function, self.x2y, pressure_force, alpha)

        # remove splash and subsplash
        f_DS = remove_splash_and_sub_splash_shift(self.particle, self.x2y, f_DS, shift_splash, shift_sub_splash)

        # update
        pressure_force_value = getattr(getattr(self.particle, pressure_force), self.x2y.source)
        return pressure_force_value + f_DS

    def advective_dynamic_stabilizer(self, pressure_force:str, velocity:str, shift_splash=False, shift_sub_splash=False):
        # main flow
        f_ADS = _advective_dynamic_stabilizer(self.particle, self.operator_function, self.x2y, pressure_force, velocity)

        # remove splash and subsplash
        f_ADS = remove_splash_and_sub_splash_shift(self.particle, self.x2y, f_ADS, shift_splash, shift_sub_splash)

        # update
        pressure_force_value = getattr(getattr(self.particle, pressure_force), self.x2y.source)
        return pressure_force_value + f_ADS

    def optimized_particle_shifting(self, shift_limit=0.2, R_p=0.2, n_p=4, C_shift=0.1):
        # main flow
        delta_r = _optimized_particle_shifting(self.particle, self.operator_function, self.x2y, R_p=R_p, n_p=n_p, C_shift=C_shift)

        # shift limitation
        return _shift_limit(delta_r, self.particle.particle_spacing, self.eta, shift_limit)

    def density_based_particle_shifting(self, density_SPH:str, shift_limit=0.2, R_p=0.2, n_p=4, C_vol=0.2):
        # main flow
        delta_r = _density_based_particle_shifting(self.particle, self.operator_function, self.x2y, density_SPH, R_p=R_p, n_p=n_p, C_vol=C_vol)

        # shift limitation
        return _shift_limit(delta_r, self.particle.particle_spacing, self.eta, shift_limit)

    def surface_fitting_shifting(self, inner2outer:bool, outer2inner:bool, C_suf=0.005):
        if not inner2outer and not outer2inner:
            raise ValueError("At least one of inner2outer or outer2inner must be True.")

        delta_r = C_suf*_surface_fitting_shifting(self, inner2outer, outer2inner)
        return delta_r

    def dynamic_particle_collision(self, collision:bool, repulsion:bool, velocity:str, pressure:str=None, pmax=None, pmin=None, lamb=0.1):
        # main flow
        delta_velocity = _dynamic_particle_collision(self.particle, self.operator_function, self.x2y, collision, repulsion, velocity, pressure, pmax, pmin, lamb)

        # update
        velocity_value = getattr(getattr(self.particle, velocity), self.x2y.source)
        return velocity_value + delta_velocity

    def advect_fields_by_particle_shifting(self, delta_r, field_keys:list):
        advect_fields_by_shift(self.particle, self.operator_function, delta_r, field_keys, self.x2y.source)

    def masked_update(self, phi:str, phi_new:torch.Tensor, mask_keys:list):
        # variables
        phi = getattr(self.particle, phi)
        phi_old = getattr(phi, self.x2y.source)
        assert phi_old.shape == phi_new.shape, "phi_old and phi_new must have the same shape."

        # make field mask
        mask = make_field_mask(self.particle, self.x2y.source, mask_keys, phi_old)

        # replace masked value
        return torch.where(mask, phi_new, phi_old)

    def masked_fill(self, phi:str, fill_value:float, mask_keys:list):
        # variables
        phi = getattr(self.particle, phi)
        phi_value = getattr(phi, self.x2y.source)

        # make field mask
        mask = make_field_mask(self.particle, self.x2y.source, mask_keys, phi_value)

        # fill masked value
        return phi_value.masked_fill(mask, fill_value)

    def shift_field_to_reference(self, phi:str, target_value:float, reference_mask_keys:list=None, reference_obj:str=None):
        # main flow
        return _shift_field_to_reference(self.particle, self.x2y, phi, target_value, reference_mask_keys, reference_obj)
