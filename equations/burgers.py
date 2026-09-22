"""
Burgers Equation 
────────────────────────────────────────────────────────────
PDE:   u_t + u*u_x = ν*u_xx,   x ∈ [−1, 1],  t ∈ [0, 0.99]
BC:    u(−1, t) = u(1, t) = 0    (homogeneous Dirichlet)
IC:    u(x, 0) = −sin(π*x)
────────────────────────────────────────────────────────────
"""

from .cauchy_problem import CauchyProblem, CauchyProblemHC
import libraries.deepxde as dde
from libraries.deepxde.backend import torch
import numpy as np

class Burgers(CauchyProblem):

    nu    = 0.01 / np.pi   # viscosity coefficient (sharp shock regime)
    x_min = -1.0
    x_max =  1.0
    t_min =  0.0
    t_max =  0.99


    def __init__(
        self,
        num_domain: int,
        num_boundary: int,
        num_test: int,
        train_distribution: str = "LHS",
        num_initial: int = None,
        ref_path: str = "equations/solutions/Burgers.npz",
    ):
        super().__init__(num_domain, num_boundary, num_test, train_distribution, num_initial, ref_path)


    @property
    def n_outputs(self) -> int:
        return 1


    @property
    def output_names(self) -> list[str]:
        return ["u"]


    def pde_residual(self, X, u):

        du_x  = dde.grad.jacobian(u, X, i=0, j=0)
        du_t  = dde.grad.jacobian(u, X, i=0, j=1)
        du_xx = dde.grad.hessian(u, X, i=0, j=0)
        return du_t + u * du_x - self.nu * du_xx


    def boundary_residual(self, X, u):
        return u  # Dirichlet BC: u = 0


    def pde_data(self) -> dde.data.TimePDE:
        
        geom = dde.geometry.Interval(self.x_min, self.x_max)
        timedomain = dde.geometry.TimeDomain(self.t_min, self.t_max)
        geomtime = dde.geometry.GeometryXTime(geom, timedomain)
        
        bc = dde.icbc.DirichletBC(
            geomtime,
            lambda x: np.zeros((x.shape[0], 1)),   # u = 0 on both boundaries
            lambda _, on_boundary: on_boundary
        )

        ic = dde.icbc.IC(
            geomtime,
            lambda x: -np.sin(np.pi * x[:, 0:1]),  # u(x, 0) = -sin(pi*x)
            lambda _, on_initial: on_initial
        )

        return dde.data.TimePDE(
            geomtime,
            self.pde_residual,
            [bc, ic],
            self.num_domain,
            self.num_boundary,
            self.num_initial,
            self.train_distribution,
            num_test=self.num_test,
        )
    

    def ref_data(self):

        data = np.load(self.ref_path)
        t_arr, x_arr, exact = data["t"], data["x"], data["usol"].T
        xx, tt = np.meshgrid(x_arr, t_arr)
        X = np.vstack((np.ravel(xx), np.ravel(tt))).T   # (N, 2): columns [x, t]
        u = exact.flatten()[:, None]                    # (N, 1)
        return X, u


class BurgersHC(CauchyProblemHC, Burgers):
    """
    Burgers with hard initial and boundary conditions:
    u(x, t) = -sin(π*x) + (1 - x²)*t * N(x, t), which is -sin(π*x) at
    t = 0 and 0 at x = ±1 by construction.
    """

    def output_transform(self, x, y):
        x_ = x[:, 0:1]
        t_ = x[:, 1:2]
        return -torch.sin(np.pi * x_) + (1 - x_ ** 2) * t_ * y