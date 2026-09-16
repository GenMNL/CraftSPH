import torch
from ..kernel import KernelFunction
from .utils import create_operator_matrix

class CSPH(KernelFunction):
    def __init__(self, particle, x2y, density:str, mass:str):
        super().__init__(particle, density, mass)
        self.particle = particle
        self.x2y = x2y

        self.V_j = self.cal_V_j(x2y)
        self._W_ij = None
        self._D1_W_ij = None
        self._Lap_W_ij = None

    @property
    def W_ij(self):
        if self._W_ij is None:
            self._W_ij = self.cal_W_ij(self.x2y)
        return self._W_ij

    @property
    def D1_W_ij(self):
        if self._D1_W_ij is None:
            self._D1_W_ij = self._CSPH_D1_W_ij(self.x2y)
        return self._D1_W_ij

    @property
    def Lap_W_ij(self):
        if self._Lap_W_ij is None:
            self._Lap_W_ij = self._CSPH_laplacian_W_ij()
        return self._Lap_W_ij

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
        return torch.stack(jac_phi, dim=1)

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

    def laplacian(self, phi:str):
        # variables
        phi = getattr(self.particle, phi)
        phi_i = getattr(phi, self.x2y.source)[:, :, None]
        phi_j = getattr(phi, self.x2y.target)[self.x2y.indices].permute(0, 2, 1)

        # cal laplacian
        lap_phi = phi_j - phi_i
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

    def laplacian_matrix(self):
        # create laplacian matrix (sparse tensor)
        lap_matrix = create_operator_matrix(self.x2y, self.Lap_W_ij)
        return lap_matrix

    def _CSPH_D1_W_ij(self, x2y):
        D1_W_ij = self.cal_D1_W_ij(x2y)

        gcm_matrix = self._inverse_moment_matrix(x2y, D1_W_ij)
        D1_W_ij = torch.einsum('nij,njr->nir', gcm_matrix, D1_W_ij)
        return D1_W_ij

    def _CSPH_laplacian_W_ij(self):
        dot_distance_and_weight = torch.sum((self.x2y.r_ij*self.D1_W_ij), dim=1, keepdim=True)
        Lap_W_ij = 2*self.V_j*dot_distance_and_weight/(self.x2y.l2_r_ij**2 + self.eta)
        return Lap_W_ij

    def _inverse_moment_matrix(self, x2y, D1_W_ij):
        # cal volume of each particle
        V_j = torch.squeeze(self.V_j, dim=1)

        # prepare moment matrix
        moment_matrix = torch.einsum('nr,nir,njr->nij', V_j, D1_W_ij, x2y.r_ij)

        # replace singular to identity
        determinant = torch.linalg.det(moment_matrix)
        mask = determinant < self.eta # thereshold
        identity_matrix = torch.eye(self.sim_dim, dtype=self.dtype, device=self.device)
        moment_matrix[mask, :, :] = identity_matrix

        # cal inverse
        gradient_correction_matrix = torch.linalg.inv(moment_matrix)
        return gradient_correction_matrix
