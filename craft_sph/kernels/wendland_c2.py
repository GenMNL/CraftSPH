import torch
import math

class WendlandC2Kernel():
    def __init__(self, particle):
        self.particle = particle
        if self.sim_dim == 2:
            self.alpha = 7/(4*math.pi*self.h**2)
        elif self.sim_dim == 3:
            self.alpha = 21/(16*math.pi*self.h**3)

    def __getattr__(self, name):
        return getattr(self.particle, name)

    def _cal_q_and_mask(self, l2_r_ij):
        self.q = l2_r_ij/self.h
        self.mask = self.q <= 2

    def W_ij(self, x2y):
        self._cal_q_and_mask(x2y.l2_r_ij)

        # cal weight function
        W_ij = torch.zeros(self.q.shape, dtype=self.dtype, device=self.device) # (N, 1, N)
        a = 1 - 0.5*self.q[self.mask]
        W_ij[self.mask] = a**4*(2*self.q[self.mask] + 1)
        W_ij = W_ij*self.alpha

        # remove outside particle
        W_ij = W_ij.masked_fill(x2y.unique_mask, 0.0)

        return W_ij

    def D1_W_ij(self, x2y):
        self._cal_q_and_mask(x2y.l2_r_ij)

        # cal weight function
        D1_W_ij = torch.zeros(self.q.shape, dtype=self.dtype, device=self.device) # (N, 1, N)
        a = 1 - 0.5*self.q[self.mask]
        D1_W_ij[self.mask] = -5*self.q[self.mask]*a**3
        D1_W_ij = D1_W_ij*self.alpha/self.h
        D1_W_ij = D1_W_ij*(x2y.r_ij/(x2y.l2_r_ij + self.eta)) # (N, C, N)
        D1_W_ij = -1*D1_W_ij # relative distance is calculated by j - i (not i - j) (i is diagonal particle)

        # remove outside particle
        D1_W_ij = D1_W_ij.masked_fill(x2y.unique_mask, 0.0)

        return D1_W_ij
