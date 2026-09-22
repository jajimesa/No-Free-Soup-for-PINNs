"""
Linear Convection (Advection) Equation
───────────────────────────────────────────────────────────────────────────
PDE:   u_t + c*u_x = 0,   c = 1,   x ∈ [0, 2π),  t ∈ [0, 1]
BC:    periodic in x     (value and x-derivative)
IC:    u(x, 0) = sin(x) + 0.5*sin(4x) + 0.25*sin(8x)
Exact: u(x, t) = u0(x − c*t)   (initial profile transported at speed c)
───────────────────────────────────────────────────────────────────────────

Reference data: equations/solutions/convection_data.npz
    Generated from the exact solution on a 256×201 (x×t) grid and cached to
    disk (same format as heat_data.npz); regenerated only if the file is
    missing.

DeepXDE loss term ordering (soft-constraint version, 4 terms total):
    [0]  PDE residual
    [1]  PeriodicBC u   (value)
    [2]  PeriodicBC u   (x-derivative)
    [3]  IC  u(x,0) = sin(x) + 0.5*sin(4x) + 0.25*sin(8x)
"""

from .cauchy_problem import CauchyProblem, CauchyProblemHC
import libraries.deepxde as dde
from libraries.deepxde.backend import torch
import numpy as np
import os

class Convection(CauchyProblem):

    c = 1.0                    # convection (advection) speed
    x_min = 0.0
    x_max = 2.0 * np.pi
    t_min = 0.0
    t_max = 1.0


    def __init__(
        self,
        num_domain: int,
        num_boundary: int,
        num_test: int,
        train_distribution: str = "LHS",
        num_initial: int = None,
        ref_path: str = "equations/solutions/convection_data.npz",
    ):
        super().__init__(num_domain, num_boundary, num_test, train_distribution, num_initial, ref_path)


    @property
    def n_outputs(self) -> int:
        return 1


    @property
    def output_names(self) -> list[str]:
        return ["u"]


    def pde_residual(self, X, u):

        du_x = dde.grad.jacobian(u, X, i=0, j=0)
        du_t = dde.grad.jacobian(u, X, i=0, j=1)
        return du_t + self.c * du_x


    def boundary_residual(self, X, u):

        m = u.shape[0] // 2
        u_x = dde.grad.jacobian(u, X, i=0, j=0)
        return [u[:m] - u[m:], u_x[:m] - u_x[m:]]


    def eval_boundary_points(self, geom, num_bc, random="LHS"):

        t = np.random.uniform(self.t_min, self.t_max, size=(num_bc, 1))
        left  = np.hstack([np.full((num_bc, 1), self.x_min), t])
        right = np.hstack([np.full((num_bc, 1), self.x_max), t])
        return np.vstack([left, right])


    @staticmethod
    def _u0(x):
 
        if isinstance(x, torch.Tensor):
            sin = torch.sin
        else:
            sin = np.sin
        return sin(x) + 0.5 * sin(4.0 * x) + 0.25 * sin(8.0 * x)   


    def pde_data(self) -> dde.data.TimePDE:

        geom = dde.geometry.Interval(self.x_min, self.x_max)
        timedomain = dde.geometry.TimeDomain(self.t_min, self.t_max)
        geomtime = dde.geometry.GeometryXTime(geom, timedomain)

        bc_u  = dde.icbc.PeriodicBC(geomtime, 0, lambda _, on_boundary: on_boundary, derivative_order=0, component=0)
        bc_ux = dde.icbc.PeriodicBC(geomtime, 0, lambda _, on_boundary: on_boundary, derivative_order=1, component=0)

        ic = dde.icbc.IC(
            geomtime,
            lambda x: self._u0(x[:, 0:1]),   # u(x,0) = sin(x) + 0.5*sin(4x) + 0.25*sin(8x)
            lambda _, on_initial: on_initial
        )

        return dde.data.TimePDE(
            geomtime,
            self.pde_residual,
            [bc_u, bc_ux, ic],
            num_domain=self.num_domain,
            num_boundary=self.num_boundary,
            num_initial=self.num_initial,
            train_distribution=self.train_distribution,
            num_test=self.num_test,
        )


    def ref_data(self):

        if not os.path.exists(self.ref_path):

            def convection_exact(x_arr: np.ndarray, t_arr: np.ndarray) -> np.ndarray:
                return self._u0(x_arr - self.c * t_arr)

            x_dim, t_dim = 256, 201
            x = np.linspace(self.x_min, self.x_max, x_dim).reshape(x_dim, 1)
            t = np.linspace(self.t_min, self.t_max, t_dim).reshape(t_dim, 1)
            usol = np.zeros((x_dim, t_dim))
            for i in range(x_dim):
                for j in range(t_dim):
                    usol[i, j] = convection_exact(x[i, 0], t[j, 0])
            np.savez(self.ref_path, x=x, t=t, usol=usol)
            print(f"[convection] Reference solution saved to '{self.ref_path}'.")

        data = np.load(self.ref_path)
        t_arr, x_arr, exact = data["t"], data["x"], data["usol"].T
        xx, tt = np.meshgrid(x_arr, t_arr)
        X = np.vstack((np.ravel(xx), np.ravel(tt))).T   # shape (N, 2): columns [x, t]
        u = exact.flatten()[:, None]                    # shape (N, 1)
        return X, u


class ConvectionHC(CauchyProblemHC, Convection):
    """
    Convection with hard initial and periodic boundary conditions.

    Periodicity in x is enforced by a Fourier feature transform with explicit
    harmonics [cos(kx), sin(kx) for k = 1..8, t] (ω = 1 because the domain
    spans exactly 2π), so the network is periodic in x by construction.
    """

    omega = 1.0            # ω = 2π/(x_max − x_min) = 1, since the domain spans 2π
    n_harmonics = 8        # explicit harmonics k = 1..8 (spectral content of u0)

    def feature_transform(self, x):
        
        x_, t_ = x[:, 0:1], x[:, 1:2]
        feats = []
        for k in range(1, self.n_harmonics + 1):
            feats.append(torch.cos(k * self.omega * x_))
            feats.append(torch.sin(k * self.omega * x_))
        feats.append(t_)
        return torch.cat(feats, dim=1)

    def output_transform(self, x, y):
       
        x_, t_ = x[:, 0:1], x[:, 1:2]
        return self._u0(x_) + t_ * y

    def apply_constraints(self, net):
        
        net.apply_feature_transform(self.feature_transform)
        net.apply_output_transform(self.output_transform)
        return net

    def embed_features(self, X):
        
        return self.feature_transform(X)
