import torch
import math

class WendlandC4Kernel():
    def __init__(self, particle):
        self.particle = particle
        if self.sim_dim == 2:
            self.alpha = 9/(4*math.pi*self.h**2)
        elif self.sim_dim == 3:
            self.alpha = 495/(256*math.pi*self.h**3)

    def __getattr__(self, name):
        return getattr(self.particle, name)

    def _cal_q_and_mask(self, l2_r_ij):
        self.q = l2_r_ij/self.h
        self.mask = self.q <= 2

    def W_ij(self, x2y):
        self._cal_q_and_mask(x2y.l2_r_ij)

        # cal weight function
        W_ij = torch.zeros(self.q.shape, dtype=self.dtype, device=self.device) # (N, 1, N)
        q = self.q[self.mask]
        a = 1 - 0.5*q
        W_ij[self.mask] = a**6*((35/12)*q**2 + 3*q + 1)
        W_ij = W_ij*self.alpha

        # remove outside particle
        W_ij = W_ij.masked_fill(x2y.unique_mask, 0.0)

        return W_ij

    def D1_W_ij(self, x2y):
        self._cal_q_and_mask(x2y.l2_r_ij)

        # cal weight function
        D1_W_ij = torch.zeros(self.q.shape, dtype=self.dtype, device=self.device) # (N, 1, N)
        q = self.q[self.mask]
        a = 1 - 0.5*q
        D1_W_ij[self.mask] = -(7/3)*q*(5*q + 2)*a**5
        D1_W_ij = D1_W_ij*self.alpha/self.h
        D1_W_ij = D1_W_ij*(x2y.r_ij/(x2y.l2_r_ij + self.eta)) # (N, C, N)
        D1_W_ij = -1*D1_W_ij # relative distance is calculated by j - i (not i - j) (i is diagonal particle)

        # remove outside particle
        D1_W_ij = D1_W_ij.masked_fill(x2y.unique_mask, 0.0)

        return D1_W_ij
