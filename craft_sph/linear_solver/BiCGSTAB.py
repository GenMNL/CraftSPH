import torch


class BiCGSTAB():
    def __init__(self, particle, pre_conditioning):
        self.particle = particle
        self.pre_conditioning = pre_conditioning

    def __getattr__(self, name):
        return getattr(self.particle, name)

    def solve(self, A, b, x, threshold):
        """BiCGSTAB
        Args:
            A (tensor): (N, N) matrix of Ax = b
            x (tensor): (N, 1) initial state of x for iterative solution
            b (tensor): (N, 1) right term of Ax = b
        Returns:
            x (tensor): (N, 1), ans of Ax = b
        """
        # set initial variables
        r0 = b - A@x
        r = r0.clone()
        p = r0.clone()
        Ap = torch.zeros_like(r0)
        alpha = 1.0
        omega = 1.0
        rho_old = 1.0
        rho_new = self.dot_product(r, r0)
        b_norm = torch.sqrt(self.dot_product(b, b)) + self.eta

        # main loop
        iteration = 0
        residual = torch.sqrt(self.dot_product(r, r))/b_norm
        while iteration < int(x.shape[0]):
            beta = (rho_new/rho_old) * (alpha/omega)
            p = r + beta*(p - omega*Ap)
            Ap = A@p

            # update correction coefficient
            alpha = rho_new / (self.dot_product(Ap, r0) + self.eta)

            s = r - alpha*Ap
            As = A@s
            omega = self.dot_product(As, s) / (self.dot_product(As, As) + self.eta)

            # replace rho_old to rho_new
            rho_old = rho_new

            # update approximate solution
            x = x + alpha*p + omega*s
            r = s - omega*As

            # cal residual and error
            rho_new = self.dot_product(r, r0)
            residual = torch.sqrt(self.dot_product(r, r))/b_norm

            # check convergence
            iteration += 1
            if residual < threshold:
                break

            # check broken
            assert torch.isfinite(residual) and torch.isfinite(alpha) and torch.isfinite(omega) and torch.isfinite(rho_new), (
                f"!!!BiCGSTAB breakdown!!! | Iteration num: {str(iteration):<6} | DoF: {int(x.shape[0])} | "
                f"residual: {residual:.3e} | alpha: {alpha:.3e} | omega: {omega:.3e} | rho_new: {rho_new:.3e}"
            )

        self.particle.PPE_iter = iteration
        self.particle.PPE_res = residual
        return x

    # dot product
    def dot_product(self, a, b):
        out = torch.sum(a*b)
        return out
