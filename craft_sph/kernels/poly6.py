import torch
import math

class Poly6Kernel():
    def __init__(self, particle):
        self.particle = particle
        if self.sim_dim == 2:
            self.alpha = 4/(math.pi*self.h**2)
        elif self.sim_dim == 3:
            self.alpha = 315/(64*math.pi*self.h**3)

    def __getattr__(self, name):
        return getattr(self.particle, name)

    def _cal_q_and_mask(self, l2_r_ij):
        self.q = l2_r_ij/self.h
        self.mask = self.q <= 1

    def W_ij(self, x2y):
        self._cal_q_and_mask(x2y.l2_r_ij)

        # cal weight function
        W_ij = torch.zeros(self.q.shape, dtype=self.dtype, device=self.device) # (N, 1, N)
        W_ij[self.mask] = (1 - self.q[self.mask]**2)**3
        W_ij = W_ij*self.alpha

        # remove outside particle
        W_ij = W_ij.masked_fill(x2y.unique_mask, 0.0)

        return W_ij

    def D1_W_ij(self, x2y):
        self._cal_q_and_mask(x2y.l2_r_ij)

        # cal weight function
        D1_W_ij = torch.zeros(self.q.shape, dtype=self.dtype, device=self.device) # (N, 1, N)
        D1_W_ij[self.mask] = -6*self.q[self.mask]*(1 - self.q[self.mask]**2)**2
        D1_W_ij = D1_W_ij*self.alpha/self.h
        D1_W_ij = D1_W_ij*(x2y.r_ij/(x2y.l2_r_ij + self.eta)) # (N, C, N)
        D1_W_ij = -1*D1_W_ij # relative distance is calculated by j - i (not i - j) (i is diagonal particle)

        # remove outside particle
        D1_W_ij = D1_W_ij.masked_fill(x2y.unique_mask, 0.0)

        return D1_W_ij
