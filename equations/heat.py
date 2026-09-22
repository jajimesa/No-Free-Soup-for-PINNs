"""
Heat Equation
───────────────────────────────────────────────────────────────
PDE:   u_t = a * u_xx,   x ∈ [0, L],  t ∈ [0, 1]
BC:    u(0, t) = u(L, t) = 0          (Dirichlet, homogeneous)
IC:    u(x, 0) = sin(n*π*x / L)
Exact: u(x, t) = exp(−n^2*π^2*a*t / L^2) * sin(n*π*x / L)
───────────────────────────────────────────────────────────────
"""

from .cauchy_problem import CauchyProblem, CauchyProblemHC
import libraries.deepxde as dde
from libraries.deepxde.backend import torch
import numpy as np
import os

class Heat(CauchyProblem):

    a = 0.4   # thermal diffusivity
    L = 1.0   # bar length
    n = 1     # sinusoidal mode
    T = 1.0

    x_min, x_max = 0.0, L
    t_min, t_max = 0.0, T


    def __init__(
        self,
        num_domain: int,
        num_boundary: int,
        num_test: int,
        train_distribution: str = "LHS",
        num_initial: int = None,
        ref_path: str = "equations/solutions/heat_data.npz",
    ):
        super().__init__(num_domain, num_boundary, num_test, train_distribution, num_initial, ref_path)


    @property
    def n_outputs(self) -> int:
        return 1

    @property
    def output_names(self) -> list[str]:
        return ["u"]


    def pde_residual(self, X, u):

        du_t  = dde.grad.jacobian(u, X, i=0, j=1)
        du_xx = dde.grad.hessian(u, X, i=0, j=0)
        return du_t - self.a * du_xx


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
            lambda x: np.sin(self.n * np.pi * x[:, 0:1] / self.L),   # u(x,0) = sin(nπx/L)
            lambda _, on_initial: on_initial
        )

        return dde.data.TimePDE(
            geomtime,
            self.pde_residual,
            [bc, ic],
            num_domain=self.num_domain,
            num_boundary=self.num_boundary,
            num_initial=self.num_initial,
            num_test=self.num_test
        )


    def ref_data(self):

        if not os.path.exists(self.ref_path):

            def heat_eq_exact(x_arr: np.ndarray, t_arr: np.ndarray) -> np.ndarray:
                return np.exp(-(self.n**2 * np.pi**2 * self.a * t_arr) / (self.L**2)) * np.sin(self.n * np.pi * x_arr / self.L)

            x_dim, t_dim = 256, 201
            x = np.linspace(self.x_min, self.x_max, x_dim).reshape(x_dim, 1)
            t = np.linspace(self.t_min, self.t_max, t_dim).reshape(t_dim, 1)
            usol = np.zeros((x_dim, t_dim))
            for i in range(x_dim):
                for j in range(t_dim):
                    usol[i, j] = heat_eq_exact(x[i, 0], t[j, 0])
            np.savez(self.ref_path, x=x, t=t, usol=usol)
            print(f"[heat_eq] Reference solution saved to '{self.ref_path}'.")

        data = np.load(self.ref_path)
        t_arr, x_arr, exact = data["t"], data["x"], data["usol"].T
        xx, tt = np.meshgrid(x_arr, t_arr)
        X = np.vstack((np.ravel(xx), np.ravel(tt))).T   # shape (N, 2): columns [x, t]
        u = exact.flatten()[:, None]                    # shape (N, 1)
        return X, u


class HeatHC(CauchyProblemHC, Heat):
    """
    Heat with hard initial and boundary conditions:
    u(x, t) = sin(nπx/L) + t*x*(L - x) * N(x, t), which is sin(nπx/L) at
    t = 0 and 0 at x = 0 and x = L by construction.
    """

    def output_transform(self, x, y):
        
        x_ = x[:, 0:1]
        t_ = x[:, 1:2]
        ic = torch.sin(self.n * np.pi * x_ / self.L)
        return ic + t_ * x_ * (self.L - x_) * y