"""Register implementations that must pass the shared test suite."""

from craft_sph.kernels.cubic_spline import CubicSplineKernel
from craft_sph.kernels.gaussian import GaussianKernel
from craft_sph.kernels.poly6 import Poly6Kernel
from craft_sph.kernels.quintic_spline import QuinticSplineKernel
from craft_sph.kernels.spiky import SpikyKernel
from craft_sph.kernels.wendland_c2 import WendlandC2Kernel
from craft_sph.kernels.wendland_c4 import WendlandC4Kernel
from craft_sph.linear_solver.BiCGSAFE import BiCGSAFE
from craft_sph.linear_solver.BiCGSTAB import BiCGSTAB
from craft_sph.linear_solver.CG import CG
from craft_sph.operators.classical_sph import ClassicalSPH
from craft_sph.operators.csph import CSPH
from craft_sph.operators.lssph import LSSPH


# Add one entry here when adding a new implementation.
KERNELS = {
    "cubic": (CubicSplineKernel, 2.0),
    "quintic": (QuinticSplineKernel, 3.0),
    "gaussian": (GaussianKernel, 3.0),
    "wendland": (WendlandC2Kernel, 2.0),
    "wendland_c2": (WendlandC2Kernel, 2.0),
    "wendland_c4": (WendlandC4Kernel, 2.0),
    "spiky": (SpikyKernel, 1.0),
    "poly6": (Poly6Kernel, 1.0),
}

OPERATORS = {
    "classical_sph": ClassicalSPH,
    "csph": CSPH,
    "lssph": LSSPH,
}

LINEAR_SOLVERS = {
    "CG": (CG, "symmetric"),
    "BiCGSTAB": (BiCGSTAB, "nonsymmetric"),
    "BiCGSAFE": (BiCGSAFE, "nonsymmetric"),
}
