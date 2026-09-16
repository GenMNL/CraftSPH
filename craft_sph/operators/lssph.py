import torch
from ..kernel import KernelFunction
from .utils import create_operator_matrix

class LSSPH(KernelFunction):
    def __init__(self, particle, x2y, density:str, mass:str):
        super().__init__(particle, density, mass)
        self.particle = particle
        self.x2y = x2y

        self.V_j = self.cal_V_j(x2y)
        self._W_ij = None
        self._moment_matrix_inv_A_q2 = None
        self._basis_A_q2 = None
        self._D1_W_ij = None
        self._D2_W_ij = None
        self._Lap_W_ij = None

    @property
    def W_ij(self):
        if self._W_ij is None:
            self._W_ij = self.cal_W_ij(self.x2y)
        return self._W_ij

    @property
    def D1_W_ij(self):
        if self._D1_W_ij is None:
            moment_matrix_inv, basis = self._moment_matrix_type_A_q2()
            self._D1_W_ij = self._LSSPH_D1_W_ij(self.W_ij, moment_matrix_inv, basis)
        return self._D1_W_ij

    @property
    def D2_W_ij(self):
        if self._D2_W_ij is None:
            moment_matrix_inv, basis = self._moment_matrix_type_A_q2()
            self._D2_W_ij = self._LSSPH_D2_W_ij(self.W_ij, moment_matrix_inv, basis)
        return self._D2_W_ij

    @property
    def Lap_W_ij(self):
        if self._Lap_W_ij is None:
            moment_matrix_inv, basis = self._moment_matrix_type_A_q2()
            self._Lap_W_ij = self._LSSPH_laplacian_W_ij(self.W_ij, moment_matrix_inv, basis)
        return self._Lap_W_ij

    def _moment_matrix_type_A_q2(self):
        if self._moment_matrix_inv_A_q2 is None:
            self._moment_matrix_inv_A_q2, self._basis_A_q2 = self._inverse_moment_matrix_type_A_q2(self.W_ij)
        return self._moment_matrix_inv_A_q2, self._basis_A_q2

    def normalized_SPH_interpolation(self, phi:str):
        # cal moment matrix and W_ij
        moment_matrix_inv, basis = self._inverse_moment_matrix_type_B_q1(self.W_ij)
        W_ij = self._LSSPH_W_ij(self.W_ij, moment_matrix_inv, basis)

        # variables
        phi = getattr(self.particle, phi)
        phi_j = getattr(phi, self.x2y.target)[self.x2y.indices].permute(0, 2, 1)

        # cal SPH interpolation
        phi_interpolated = phi_j*W_ij*self.V_j
        phi_interpolated = torch.sum(phi_interpolated, dim=2)
        return phi_interpolated

    def gradient(self, phi:str):
        # variables
        phi = getattr(self.particle, phi)
        phi_i = getattr(phi, self.x2y.source)[:, :, None]
        phi_j = getattr(phi, self.x2y.target)[self.x2y.indices].permute(0, 2, 1)

        # cal gradient
        grad_phi = self.V_j*(phi_j - phi_i)
        grad_phi = grad_phi*self.D1_W_ij
        grad_phi = torch.sum(grad_phi, dim=2)
        return grad_phi

    def jacobian(self, phi:str):
        # variables
        phi = getattr(self.particle, phi)
        phi_i = getattr(phi, self.x2y.source)[:, :, None]
        phi_j = getattr(phi, self.x2y.target)[self.x2y.indices].permute(0, 2, 1)

        # cal jacobian
        jac_phi = []
        for dim in range(phi_i.shape[1]):
            grad_phi_dim = self.V_j*(phi_j - phi_i)[:, dim:dim+1, :]
            grad_phi_dim = grad_phi_dim*self.D1_W_ij
            grad_phi_dim = torch.sum(grad_phi_dim, dim=2)
            jac_phi.append(grad_phi_dim)
        jac_phi = torch.stack(jac_phi, dim=1)
        return jac_phi

    def divergence(self, phi:str):
        # variables
        phi = getattr(self.particle, phi)
        phi_i = getattr(phi, self.x2y.source)[:, :, None]
        phi_j = getattr(phi, self.x2y.target)[self.x2y.indices].permute(0, 2, 1)

        # cal divergence
        dot_phi_and_weight = torch.sum(((phi_j - phi_i)*self.D1_W_ij), dim=1, keepdim=True)
        div_phi = self.V_j*dot_phi_and_weight
        div_phi = torch.sum(div_phi, dim=2)
        return div_phi

    def rotation(self, phi:str):
        jac_phi = self.jacobian(phi)
        if self.sim_dim == 2:
            return jac_phi[:, 1:2, 0] - jac_phi[:, 0:1, 1]
        rot_phi = []
        rot_phi.append(jac_phi[:, 2, 1] - jac_phi[:, 1, 2])
        rot_phi.append(jac_phi[:, 0, 2] - jac_phi[:, 2, 0])
        rot_phi.append(jac_phi[:, 1, 0] - jac_phi[:, 0, 1])
        return torch.stack(rot_phi, dim=1)

    def hessian(self, phi:str):
        phi = getattr(self.particle, phi)
        phi_i = getattr(phi, self.x2y.source)[:, :, None]
        phi_j = getattr(phi, self.x2y.target)[self.x2y.indices].permute(0, 2, 1)

        hess_phi = []
        for component in range(phi_i.shape[1]):
            hess_phi_component = []
            for dim_i in range(self.sim_dim):
                hess_phi_dim = []
                for dim_j in range(self.sim_dim):
                    weight = self.V_j*self.D2_W_ij[:, dim_i, dim_j:dim_j+1, :]
                    hess_phi_ij = (phi_j - phi_i)[:, component:component+1, :]*weight
                    hess_phi_dim.append(torch.sum(hess_phi_ij, dim=2))
                hess_phi_component.append(torch.cat(hess_phi_dim, dim=1))
            hess_phi.append(torch.stack(hess_phi_component, dim=1))
        hess_phi = torch.stack(hess_phi, dim=1)
        if hess_phi.shape[1] == 1:
            return hess_phi[:, 0, :, :]
        return hess_phi

    def laplacian(self, phi:str):
        phi = getattr(self.particle, phi)
        phi_i = getattr(phi, self.x2y.source)[:, :, None]
        phi_j = getattr(phi, self.x2y.target)[self.x2y.indices].permute(0, 2, 1)

        lap_phi = self.V_j*(phi_j - phi_i)
        lap_phi = lap_phi*self.Lap_W_ij
        lap_phi = torch.sum(lap_phi, dim=2)
        return lap_phi

    def gradient_matrix(self):
        grad_matrix = []
        for dim in range(self.sim_dim):
            grad_matrix.append(create_operator_matrix(self.x2y, self.V_j*self.D1_W_ij[:, dim:dim+1, :]))
        return grad_matrix

    def jacobian_matrix(self):
        return self.gradient_matrix()

    def divergence_matrix(self):
        return self.gradient_matrix()

    def rotation_matrix(self):
        return self.gradient_matrix()

    def hessian_matrix(self):
        hess_matrix = []
        for dim_i in range(self.sim_dim):
            hess_matrix_dim = []
            for dim_j in range(self.sim_dim):
                weight = self.V_j*self.D2_W_ij[:, dim_i, dim_j:dim_j+1, :]
                hess_matrix_dim.append(create_operator_matrix(self.x2y, weight))
            hess_matrix.append(hess_matrix_dim)
        return hess_matrix

    def laplacian_matrix(self):
        # weight
        laplacian_weight = self.V_j*self.Lap_W_ij

        # create laplacian matrix (sparse tensor)
        lap_matrix = create_operator_matrix(self.x2y, laplacian_weight)
        return lap_matrix

    def _LSSPH_W_ij(self, W_ij, moment_matrix_inv, basis):
        return self._cal_weight(W_ij, moment_matrix_inv, basis, "interpolation")

    def _LSSPH_D1_W_ij(self, W_ij, moment_matrix_inv, basis):
        D1_W_ij = []
        for dim in range(self.sim_dim):
            D1_W_ij.append(self._cal_weight(W_ij, moment_matrix_inv, basis, f"D1_{dim}"))
        return torch.cat(D1_W_ij, dim=1)

    def _LSSPH_D2_W_ij(self, W_ij, moment_matrix_inv, basis):
        D2_W_ij = []
        for dim_i in range(self.sim_dim):
            D2_W_ij_dim = []
            for dim_j in range(self.sim_dim):
                D2_W_ij_dim.append(self._cal_weight(W_ij, moment_matrix_inv, basis, f"D2_{dim_i}_{dim_j}"))
            D2_W_ij.append(torch.cat(D2_W_ij_dim, dim=1))
        return torch.stack(D2_W_ij, dim=1)

    def _LSSPH_laplacian_W_ij(self, W_ij, moment_matrix_inv, basis):
        return self._cal_weight(W_ij, moment_matrix_inv, basis, "laplacian")

    def _cal_weight(self, W_ij, moment_matrix_inv, basis, derivative):
        # derivative basis
        num_basis = basis.shape[1]
        derivative_basis = torch.zeros(num_basis, dtype=self.dtype, device=self.device)

        if derivative == "interpolation":
            derivative_basis[0] = 1.0
        elif derivative.startswith("D1"):
            dim = int(derivative[-1])
            derivative_basis[dim] = 1.0/(self.h + self.eta)
        elif derivative == "laplacian":
            P2_start = self.sim_dim
            derivative_basis[P2_start:P2_start + self.sim_dim] = 1.0/(self.h + self.eta)**2
        elif derivative.startswith("D2"):
            dim_i = int(derivative[-3])
            dim_j = int(derivative[-1])
            P2_start = self.sim_dim
            if dim_i == dim_j:
                derivative_basis[P2_start + dim_i] = 1.0/(self.h + self.eta)**2
            else:
                dim_min = min(dim_i, dim_j)
                dim_max = max(dim_i, dim_j)
                index = P2_start + self.sim_dim
                for i in range(self.sim_dim):
                    for j in range(i+1, self.sim_dim):
                        if i == dim_min and j == dim_max:
                            derivative_basis[index] = 1.0/(self.h + self.eta)**2
                        index += 1

        # update weight
        weight = torch.einsum('p,npq,nqr->nr', derivative_basis, moment_matrix_inv, basis)
        weight = weight[:, None, :]*W_ij
        weight = weight.masked_fill(self.x2y.unique_mask, 0.0)
        return weight

    def _inverse_moment_matrix_type_B_q1(self, W_ij):
        basis = self._polynomial_basis_type_B_q1()
        return self._inverse_moment_matrix(W_ij, basis)

    def _inverse_moment_matrix_type_A_q2(self, W_ij):
        basis = self._polynomial_basis_type_A_q2()
        second_order_start = self.sim_dim
        return self._inverse_moment_matrix(W_ij, basis, second_order_start)

    def _polynomial_basis_type_B_q1(self):
        # polynomial basis vector
        basis = [torch.ones_like(self.x2y.l2_r_ij)]

        s_ij = self.x2y.r_ij/(self.h + self.eta)
        basis.append(s_ij)

        basis = torch.cat(basis, dim=1)
        return basis

    def _polynomial_basis_type_A_q2(self):
        # polynomial basis vector
        basis = []

        s_ij = self.x2y.r_ij/(self.h + self.eta)
        basis.append(s_ij)

        P2 = [s_ij**2]
        for i in range(self.sim_dim):
            for j in range(i+1, self.sim_dim):
                P2.append(2*s_ij[:, i:i+1, :]*s_ij[:, j:j+1, :])
        P2 = torch.cat(P2, dim=1)
        basis.append(0.5*P2)

        basis = torch.cat(basis, dim=1)
        return basis

    def _inverse_moment_matrix(self, W_ij, basis, second_order_start=None):
        # moment matrix
        V_j = torch.squeeze(self.V_j, dim=1)
        weighted_W_ij = V_j*W_ij[:, 0, :]
        moment_matrix = torch.einsum('nr,nir,njr->nij', weighted_W_ij, basis, basis)

        # regularization for ill-posed moment matrix
        num_basis = moment_matrix.shape[1]
        num_particle = moment_matrix.shape[0]

        # create mask
        lambda_i = self._sparsity_lambda()
        surface_mask = self._surface_mask()
        singular_mask = torch.linalg.det(moment_matrix) < self.eta
        full_regularization_mask = lambda_i < 0.01

        # stabilization
        regularization_diagonal = torch.zeros((num_particle, num_basis), dtype=self.dtype, device=self.device)
        if second_order_start is None:
            regularization_diagonal[full_regularization_mask, :] = 1.0
        else:
            second_order_regularization_mask = torch.logical_and(lambda_i >= 0.01, surface_mask)
            regularization_diagonal[full_regularization_mask, :] = 1.0
            regularization_diagonal[second_order_regularization_mask, second_order_start:] = 1.0
        regularization_diagonal[singular_mask, :] = 1.0
        moment_matrix = moment_matrix + 1e-3*torch.diag_embed(regularization_diagonal)

        # inverse of moment matrix
        moment_matrix_inv = torch.linalg.inv(moment_matrix)
        return moment_matrix_inv, basis

    def _sparsity_lambda(self):
        unit_r_ij = self.x2y.r_ij/torch.sqrt(self.x2y.l2_r_ij**2 + self.eta)
        valid_mask = torch.logical_not(self.x2y.unique_mask)

        direction_matrix = torch.einsum('nr,nir,njr->nij', valid_mask[:, 0, :], unit_r_ij, unit_r_ij)
        neighbor_count = torch.sum(valid_mask[:, 0, :], dim=1, keepdim=True)

        direction_matrix = self.sim_dim*direction_matrix/(neighbor_count[:, :, None] + self.eta)
        eigenvalues = torch.linalg.eigvalsh(direction_matrix)
        return eigenvalues[:, 0]

    def _surface_mask(self):
        free_surface = getattr(self.particle.free_surface, self.x2y.source)
        sub_free_surface = getattr(self.particle.sub_free_surface, self.x2y.source)
        splash = getattr(self.particle.splash, self.x2y.source)
        return torch.squeeze(free_surface | sub_free_surface | splash)
