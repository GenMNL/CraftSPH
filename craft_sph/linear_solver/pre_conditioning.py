import torch

class IdentityPreconditioner():
    def solve(self, b):
        return b


class ILUPreconditioner():
    def __init__(self, A, eta):
        self.eta = eta
        self.L, self.U = self._factorize(A)

    def solve(self, b):
        y = torch.linalg.solve_triangular(self.L, b, upper=False, unitriangular=True)
        return torch.linalg.solve_triangular(self.U, y, upper=True)

    def _factorize(self, A):
        if A.layout == torch.sparse_coo:
            A = A.coalesce().to_dense()
        elif A.layout != torch.strided:
            A = A.to_dense()

        A = A.clone()
        n = A.shape[0]
        non_zero = A != 0
        diag_index = torch.arange(n, dtype=torch.long, device=A.device)
        non_zero[diag_index, diag_index] = True

        L = torch.eye(n, dtype=A.dtype, device=A.device)
        U = torch.zeros_like(A)
        eps = torch.as_tensor(self.eta, dtype=A.dtype, device=A.device)

        for i in range(n):
            upper_cols = torch.nonzero(non_zero[i, i:], as_tuple=False).flatten() + i
            for j in upper_cols:
                if i == 0:
                    sum_lu = torch.zeros((), dtype=A.dtype, device=A.device)
                else:
                    sum_lu = torch.sum(L[i, :i]*U[:i, j])
                U[i, j] = A[i, j] - sum_lu

            if torch.abs(U[i, i]) < eps:
                U[i, i] = torch.sign(U[i, i])*eps
                if U[i, i] == 0:
                    U[i, i] = eps

            lower_rows = torch.nonzero(non_zero[i + 1:, i], as_tuple=False).flatten() + i + 1
            for j in lower_rows:
                if i == 0:
                    sum_lu = torch.zeros((), dtype=A.dtype, device=A.device)
                else:
                    sum_lu = torch.sum(L[j, :i]*U[:i, i])
                L[j, i] = (A[j, i] - sum_lu)/U[i, i]

        return L, U


def diag_scaling(A, b=None):
    if A.layout == torch.sparse_coo:
        A = A.coalesce().to_dense()
    elif A.layout != torch.strided:
        A = A.to_dense()

    diag = torch.diagonal(A).reshape(-1, 1)
    eps = torch.finfo(A.dtype).eps
    scale = torch.where(torch.abs(diag) > eps, 1.0/diag, torch.ones_like(diag))

    class DiagScalingPreconditioner():
        def solve(self, b):
            return scale*b

    return DiagScalingPreconditioner()


def ilu(A, eta):
    return ILUPreconditioner(A, eta)


def build_preconditioner(name, A, eta):
    if name is None:
        return IdentityPreconditioner()
    if name == "diag_scaling":
        return diag_scaling(A)
    if name == "ILU":
        return ilu(A, eta)
    raise ValueError("Incorrect preconditioning name.")
