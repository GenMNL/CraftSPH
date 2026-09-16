import torch


class BiCGSAFE():
    def __init__(self, particle, pre_conditioning):
        self.particle = particle
        self.pre_conditioning = pre_conditioning

    def __getattr__(self, name):
        return getattr(self.particle, name)

    def solve(self, A, b, x, threshold):
        """BiCGSafe
        Args:
            A (tensor): (N, N) matrix of Ax = b
            x (tensor): (N, 1) initial state of x for iterative solution
            b (tensor): (N, 1) right term of Ax = b
        Returns:
            x (tensor): (N, 1), ans of Ax = b
        """
        # set initial variables
        r = b - A@x
        rtld = r.clone()
        mr = r.clone()
        amr = A@mr
        p = mr.clone()
        ap = amr.clone()
        y = torch.zeros_like(r)
        u = torch.zeros_like(r)
        z = torch.zeros_like(r)
        au = torch.zeros_like(r)
        beta = 0.0
        rho_old = self.dot_product(rtld, r)
        b_norm = torch.sqrt(self.dot_product(b, b)) + self.eta

        # main loop
        iteration = 0
        residual = torch.sqrt(self.dot_product(r, r))/b_norm
        while iteration < int(x.shape[0]):
            # update alpha
            alpha_denominator = self.dot_product(ap, rtld)
            alpha = rho_old/(alpha_denominator + self.eta)

            # minimize associate residual
            dot_yy = self.dot_product(y, y)
            dot_amr_r = self.dot_product(amr, r)
            dot_y_r = self.dot_product(y, r)
            dot_amr_y = self.dot_product(amr, y)
            dot_amr_amr = self.dot_product(amr, amr)

            if iteration == 0:
                qsi = dot_amr_r/(dot_amr_amr + self.eta)
                eta = 0.0
            else:
                denominator = dot_amr_amr*dot_yy - dot_amr_y*dot_amr_y
                qsi = (dot_yy*dot_amr_r - dot_y_r*dot_amr_y)/(denominator + self.eta)
                eta = (dot_amr_amr*dot_y_r - dot_amr_y*dot_amr_r)/(denominator + self.eta)

            # update search vectors
            t = qsi*ap + eta*y
            u = t + eta*beta*u
            au = A@u
            z = qsi*mr + eta*z - alpha*u
            y = qsi*amr + eta*y - alpha*au

            # update approximate solution and residual
            x = x + alpha*p + z
            r = r - alpha*ap - y

            # cal residual and error
            residual_abs = torch.sqrt(self.dot_product(r, r))
            residual = residual_abs/b_norm

            # check convergence
            iteration += 1
            if residual < threshold:
                break

            # update BiCG recurrence
            rho = self.dot_product(rtld, r)
            beta = (rho/(rho_old + self.eta))*(alpha/(qsi + self.eta))
            mr = r.clone()
            amr = A@mr
            p = mr + beta*(p - u)
            ap = amr + beta*(ap - au)
            rho_old = rho

            # check broken
            eta_isfinite = torch.isfinite(eta) if torch.is_tensor(eta) else True
            assert torch.isfinite(residual) and torch.isfinite(alpha) and torch.isfinite(qsi) and eta_isfinite and torch.isfinite(rho), (
                f"!!!BiCGSAFE breakdown!!! | Iteration num: {str(iteration):<6} | DoF: {int(x.shape[0])} | "
                f"residual: {residual:.3e} | alpha: {alpha:.3e} | qsi: {qsi:.3e} | eta: {eta:.3e} | rho: {rho:.3e}"
            )

        self.particle.PPE_iter = iteration
        self.particle.PPE_res = residual
        return x

    # dot product
    def dot_product(self, a, b):
        out = torch.sum(a*b)
        return out
