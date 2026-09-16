import torch
import math

class QuinticSplineKernel():
    def __init__(self, particle):
        self.particle = particle
        if self.sim_dim == 2:
            self.alpha = 7/(478*math.pi*self.h**2)
        elif self.sim_dim == 3:
            self.alpha = 1/(120*math.pi*self.h**3)

    def __getattr__(self, name):
        return getattr(self.particle, name)

    def _cal_q_and_mask(self, l2_r_ij):
        self.q = l2_r_ij/self.h
        self.mask_3r = (self.q <= 3) & (self.q >= 2)
        self.mask_2r = (self.q <= 2) & (self.q >= 1)
        self.mask_r = self.q <= 1

    def W_ij(self, x2y):
        self._cal_q_and_mask(x2y.l2_r_ij)

        # cal weight function
        W_ij = torch.zeros(self.q.shape, dtype=self.dtype, device=self.device) # (N, 1, N)
        W_ij[self.mask_3r] = (3 - self.q[self.mask_3r])**5
        W_ij[self.mask_2r] = (3 - self.q[self.mask_2r])**5 - 6*(2 - self.q[self.mask_2r])**5
        W_ij[self.mask_r] = (3 - self.q[self.mask_r])**5 - 6*(2 - self.q[self.mask_r])**5 + 15*(1- self.q[self.mask_r])**5
        W_ij = W_ij*self.alpha

        # remove outside particle
        W_ij = W_ij.masked_fill(x2y.unique_mask, 0.0)

        return W_ij

    def D1_W_ij(self, x2y):
        self._cal_q_and_mask(x2y.l2_r_ij)

        # cal weight function
        D1_W_ij = torch.zeros(self.q.shape, dtype=self.dtype, device=self.device) # (N, 1, N)
        D1_W_ij[self.mask_3r] = (3 - self.q[self.mask_3r])**4
        D1_W_ij[self.mask_2r] = (3 - self.q[self.mask_2r])**4 - 6*(2 - self.q[self.mask_2r])**4
        D1_W_ij[self.mask_r] = (3 - self.q[self.mask_r])**4 - 6*(2 - self.q[self.mask_r])**4 + 15*(1- self.q[self.mask_r])**4
        D1_W_ij = -5*D1_W_ij*self.alpha/self.h
        D1_W_ij = D1_W_ij*(x2y.r_ij/(x2y.l2_r_ij + self.eta)) # (N, C, N)
        D1_W_ij = -1*D1_W_ij # relative distance is calculated by j - i (not i - j) (i is diagonal particle)

        # remove outsid particle
        D1_W_ij = D1_W_ij.masked_fill(x2y.unique_mask, 0.0)

        return D1_W_ij
