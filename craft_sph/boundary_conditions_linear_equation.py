import torch
from .functions_and_operators import FunctionsAndOperators
from .boundary.linear_equation import boundary_diag, boundary_interpolation_matrix, select_boundary_matrix, column_value


class BoundaryConditionsLinearEquation():
    def __init__(self, particle, x2y:str=None, density:str=None, mass:str=None):
        self.particle = particle
        self.x2y = getattr(particle.neighbor, x2y) if x2y is not None else None
        self.key_rho = density
        self.key_m = mass
        self.function_and_operator = None
        if x2y is not None:
            self.function_and_operator = FunctionsAndOperators(particle, x2y, density, mass)

    def __getattr__(self, name):
        return getattr(self.particle, name)

    def reset_information(self, x2y:str):
        self.__init__(self.particle, x2y, self.key_rho, self.key_m)

    def SPH_interpolation(self, phi:str, normalization=False):
        return self.function_and_operator.SPH_interpolation(phi, normalization=normalization)

    def Dirichlet_source(self, A_matrix, b_vector, mask_dirichlet, value=0.0):
        N, _ = b_vector.shape
        dtype = A_matrix.dtype
        device = A_matrix.device

        # index and value of A_matrix
        row, col = A_matrix.indices()
        val = A_matrix.values()

        # Dirichlet index
        dirichlet_idx = torch.nonzero(mask_dirichlet.flatten()).flatten()

        # update b_vector
        value = column_value(value, N, dtype, device)
        dirichlet_value = value.masked_fill(~mask_dirichlet, 0.0)
        b_new = b_vector - A_matrix@dirichlet_value
        b_new = torch.where(mask_dirichlet, value, b_new)

        # A[i, j] = 0, if i != j
        mask_dirichlet = mask_dirichlet.flatten()
        keep_mask = ~mask_dirichlet[row] & ~mask_dirichlet[col]
        new_row = row[keep_mask]
        new_col = col[keep_mask]
        new_val = val[keep_mask]

        # A[i, j] = 1, if i = j
        diag_val = torch.ones_like(dirichlet_idx, dtype=dtype, device=device)
        new_row = torch.cat([new_row, dirichlet_idx], dim=0)
        new_col = torch.cat([new_col, dirichlet_idx], dim=0)
        new_val = torch.cat([new_val, diag_val], dim=0)

        # create new A_matrix
        A_new = torch.sparse_coo_tensor(indices=torch.stack([new_row, new_col]), values=new_val,
                                        size=(N, N), dtype=dtype, device=device).coalesce()
        return A_new, b_new

    def Dirichlet_boundary(self, A_matrix, A_matrix_boundary, b_vector, key, value=0.0):
        # get boundary of key
        A_matrix_boundary_component = select_boundary_matrix(A_matrix_boundary, self.particle, key)
        if A_matrix_boundary_component.shape[1] == 0:
            return A_matrix.coalesce(), b_vector

        # update A_matrix
        A_matrix = A_matrix + boundary_diag(A_matrix_boundary_component)

        # update b_vector
        value = column_value(value, A_matrix_boundary_component.shape[1], A_matrix.dtype, A_matrix.device)
        b_vector = b_vector - torch.sparse.mm(A_matrix_boundary_component, value)
        return A_matrix.coalesce(), b_vector

    def Neumann_boundary(self, A_matrix, A_matrix_boundary, b_vector, key, value, distance_from_boundary:str):
        A_matrix_boundary_component = select_boundary_matrix(A_matrix_boundary, self.particle, key)

        if A_matrix_boundary_component.shape[1] == 0:
            return A_matrix.coalesce(), b_vector

        distance_from_boundary = getattr(self.particle, distance_from_boundary)
        distance_from_boundary = getattr(distance_from_boundary, self.x2y.source)
        value = column_value(value, A_matrix_boundary_component.shape[1], A_matrix.dtype, A_matrix.device)
        boundary_value = value*distance_from_boundary

        # update A_matrix
        A_matrix_boundary_diag = boundary_diag(A_matrix_boundary_component)
        W_ij = self.function_and_operator.cal_W_ij(self.x2y)
        V_j = self.function_and_operator.cal_V_j(self.x2y)
        shepard_filter = torch.sum(V_j*W_ij, dim=2, keepdim=True)
        interpolation_weight = torch.squeeze(W_ij*V_j/(shepard_filter + self.particle.eta), dim=1)
        del W_ij, V_j
        A_matrix_boundary_interpolation = boundary_interpolation_matrix(A_matrix_boundary_component,
                                                                        interpolation_weight, self.x2y,
                                                                        A_matrix.shape[0])
        del interpolation_weight
        A_matrix = A_matrix + A_matrix_boundary_diag
        del A_matrix_boundary_diag
        A_matrix = A_matrix + A_matrix_boundary_interpolation
        del A_matrix_boundary_interpolation

        # update b_vector
        b_vector_boundary = torch.sparse.mm(A_matrix_boundary_component, boundary_value)
        b_vector = b_vector - b_vector_boundary
        return A_matrix.coalesce(), b_vector
