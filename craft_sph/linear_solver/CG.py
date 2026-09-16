import torch


class CG():
    def __init__(self, particle, pre_conditioning):
        self.particle = particle
        self.pre_conditioning = pre_conditioning

    def __getattr__(self, name):
        return getattr(self.particle, name)

    def solve(self, A, b, x, threshold):
        """Conjugate gradient solver for symmetric positive definite systems."""
        r = b - A@x
        p = r.clone()
        rr_old = self.dot_product(r, r)
        b_norm = torch.sqrt(self.dot_product(b, b)) + self.eta

        iteration = 0
        residual = torch.sqrt(rr_old)/b_norm
        while iteration < int(x.shape[0]):
            Ap = A@p
            alpha = rr_old/(self.dot_product(p, Ap) + self.eta)
            x = x + alpha*p
            r = r - alpha*Ap

            rr_new = self.dot_product(r, r)
            residual = torch.sqrt(rr_new)/b_norm

            iteration += 1
            if residual < threshold:
                break

            # check broken
            assert torch.isfinite(residual) and torch.isfinite(alpha) and torch.isfinite(rr_new), (
                f"!!!CG breakdown!!! | Iteration num: {str(iteration):<6} | DoF: {int(x.shape[0])} | "
                f"residual: {residual:.3e} | alpha: {alpha:.3e} | rr_new: {rr_new:.3e}"
            )

            beta = rr_new/(rr_old + self.eta)
            p = r + beta*p
            rr_old = rr_new

        self.particle.PPE_iter = iteration
        self.particle.PPE_res = residual
        return x

    def dot_product(self, a, b):
        return torch.sum(a*b)
