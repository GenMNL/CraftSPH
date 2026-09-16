import torch
from .kernels.cubic_spline import CubicSplineKernel
from .kernels.quintic_spline import QuinticSplineKernel
from .kernels.gaussian import GaussianKernel
from .kernels.wendland_c2 import WendlandC2Kernel
from .kernels.wendland_c4 import WendlandC4Kernel
from .kernels.spiky import SpikyKernel
from .kernels.poly6 import Poly6Kernel

class KernelFunction():
    def __init__(self, particle, density:str, mass:str):
        self.particle = particle
        self.key_rho = density
        self.key_m = mass

        # kernel
        if particle.kernel == "cubic":
            self.kernel_function = CubicSplineKernel(particle)
        elif particle.kernel == "quintic":
            self.kernel_function = QuinticSplineKernel(particle)
        elif particle.kernel == "gaussian":
            self.kernel_function = GaussianKernel(particle)
        elif particle.kernel == "wendland":
            self.kernel_function = WendlandC2Kernel(particle)
        elif particle.kernel == "wendland_c2":
            self.kernel_function = WendlandC2Kernel(particle)
        elif particle.kernel == "wendland_c4":
            self.kernel_function = WendlandC4Kernel(particle)
        elif particle.kernel == "spiky":
            self.kernel_function = SpikyKernel(particle)
        elif particle.kernel == "poly6":
            self.kernel_function = Poly6Kernel(particle)

    def __getattr__(self, name):
        return getattr(self.particle, name)

    @property
    def rho(self):
        return getattr(self.particle, self.key_rho)

    @property
    def m(self):
        return getattr(self.particle, self.key_m)

    def kernel_interpolation(self, x2y, phi:str, normalization=False):
        # cal SPH interpolation
        V_j = self.cal_V_j(x2y)

        # normalization or not
        if normalization:
            W_ij = self.kernel_function.W_ij(x2y)
            shepard_filter = torch.sum(V_j*W_ij, dim=2, keepdim=True)
            W_ij = W_ij/(shepard_filter + self.eta)
        else:
            W_ij = self.cal_W_ij(x2y)

        # variables
        phi = getattr(self.particle, phi)
        phi_j = getattr(phi, x2y.target)[x2y.indices].permute(0, 2, 1)

        # cal SPH interpolation
        phi_interpolated = phi_j*W_ij
        phi_interpolated = phi_interpolated*V_j
        phi_interpolated = torch.sum(phi_interpolated, dim=2)
        return phi_interpolated

    def cal_V_j(self, x2y):
        # variable
        rho_j = getattr(self.rho, x2y.target)[x2y.indices].permute(0, 2, 1)
        m_j = getattr(self.m, x2y.target)[x2y.indices].permute(0, 2, 1) # (N, 1, max_sampling)

        V_j = m_j/(rho_j + self.eta)
        return V_j

    def cal_W_ij(self, x2y):
        W_ij = self.kernel_function.W_ij(x2y)
        return W_ij

    def cal_D1_W_ij(self, x2y):
        D1_W_ij = self.kernel_function.D1_W_ij(x2y)
        return D1_W_ij
