"""
Screened Poisson / Steady Helmholtz Equation (2D, stationary)
───────────────────────────────────────────────────────────────────────────
PDE:   −Δu + k^2*u = f,   (x, y) ∈ [0, 2π)^2,   k = 4
BC:    periodic in x and y     (value and normal derivative)


Manufactured solution (no external data):
    u*(x, y) = sin(m_1*x)*sin(m_2*y)
    f(x, y)  = (m_1^2 + m_2^2 + k^2)*sin(m_1*x)*sin(m_2*y)
with (m_1, m_2) = (2, 3) by default (class attributes, parametrizable).
───────────────────────────────────────────────────────────────────────────

DeepXDE loss term ordering (soft-constraint version, 5 terms total):
    [0]  PDE residual
    [1]  PeriodicBC  x-axis   (value)
    [2]  PeriodicBC  x-axis   (x-derivative)
    [3]  PeriodicBC  y-axis   (value)
    [4]  PeriodicBC  y-axis   (y-derivative)
"""

from .cauchy_problem import CauchyProblem, CauchyProblemHC
import libraries.deepxde as dde
from libraries.deepxde.backend import torch
import numpy as np
import os

class Helmholtz(CauchyProblem):

    k  = 4.0    # screening wavenumber
    m1 = 2      # spatial frequency along x
    m2 = 3      # spatial frequency along y

    x_min, x_max = 0.0, 2.0 * np.pi
    y_min, y_max = 0.0, 2.0 * np.pi


    def __init__(
        self,
        num_domain: int,
        num_boundary: int,
        num_test: int,
        train_distribution: str = "LHS",
        num_initial: int = None,
        ref_path: str = "equations/solutions/helmholtz_data.npz",
    ):
        super().__init__(num_domain, num_boundary, num_test, train_distribution, num_initial, ref_path)


    @property
    def n_outputs(self) -> int:
        return 1

    @property
    def output_names(self) -> list[str]:
        return ["u"]

    @property
    def is_stationary(self) -> bool:
        return True

    @property
    def axis_labels(self) -> tuple[str, str]:
        return ("x", "y")


    def _source(self, x_, y_):
        """
        Manufactured source f = (m_1^2 + m_2^2 + k^2)*sin(m_1x)*sin(m_2y).
        Works for both NumPy arrays and torch tensors.
        """
        sin = torch.sin if isinstance(x_, torch.Tensor) else np.sin
        amp = self.m1 ** 2 + self.m2 ** 2 + self.k ** 2
        return amp * sin(self.m1 * x_) * sin(self.m2 * y_)


    def pde_residual(self, X, u):

        u_xx = dde.grad.hessian(u, X, i=0, j=0)
        u_yy = dde.grad.hessian(u, X, i=1, j=1)
        f = self._source(X[:, 0:1], X[:, 1:2])
        return -(u_xx + u_yy) + self.k ** 2 * u - f


    def boundary_residual(self, X, u):
        """
        Periodic BC residual for the physics score, on the torus [0, 2π)^2.

        The periodicity relates opposite faces of the square, so it is not
        pointwise. The pairing is carried by the row order of `X`: four equal
        blocks of m = len(X)//4 rows, holding the left (x=x_min), right
        (x=x_max), bottom (y=y_min) and top (y=y_max) faces in that order
        (see `eval_boundary_points`). Returns the value and normal-derivative
        gaps across each pair of faces, as a list of (m, 1) residuals.
        """
        m = u.shape[0] // 4
        u_x = dde.grad.jacobian(u, X, i=0, j=0)
        u_y = dde.grad.jacobian(u, X, i=0, j=1)
        left, right  = slice(0, m), slice(m, 2 * m)
        bottom, top  = slice(2 * m, 3 * m), slice(3 * m, 4 * m)
        return [
            u[left] - u[right],          # value periodicity across x-faces
            u_x[left] - u_x[right],      # x-derivative periodicity across x-faces
            u[bottom] - u[top],          # value periodicity across y-faces
            u_y[bottom] - u_y[top],      # y-derivative periodicity across y-faces
        ]


    def eval_boundary_points(self, geom, num_bc, random="LHS"):
        """
        Samples `num_bc` paired periodic points per face pair: `num_bc` left
        points (x=x_min) over their right matches (x=x_max) at the same y,
        then `num_bc` bottom points (y=y_min) over their top matches
        (y=y_max) at the same x. The four blocks are stacked left/right/
        bottom/top so `boundary_residual` can read the pairing off the row
        order.
        """
        y = np.random.uniform(self.y_min, self.y_max, size=(num_bc, 1))
        x = np.random.uniform(self.x_min, self.x_max, size=(num_bc, 1))
        left   = np.hstack([np.full((num_bc, 1), self.x_min), y])
        right  = np.hstack([np.full((num_bc, 1), self.x_max), y])
        bottom = np.hstack([x, np.full((num_bc, 1), self.y_min)])
        top    = np.hstack([x, np.full((num_bc, 1), self.y_max)])
        return np.vstack([left, right, bottom, top])


    def pde_data(self) -> dde.data.PDE:

        geom = dde.geometry.Rectangle([self.x_min, self.y_min], [self.x_max, self.y_max])

        # Periodicity on each axis: value (order 0) and derivative (order 1),
        # distinguished by component_x (0 = x-axis, 1 = y-axis).
        bc_x  = dde.icbc.PeriodicBC(geom, 0, lambda _, on_boundary: on_boundary, derivative_order=0, component=0)
        bc_xd = dde.icbc.PeriodicBC(geom, 0, lambda _, on_boundary: on_boundary, derivative_order=1, component=0)
        bc_y  = dde.icbc.PeriodicBC(geom, 1, lambda _, on_boundary: on_boundary, derivative_order=0, component=0)
        bc_yd = dde.icbc.PeriodicBC(geom, 1, lambda _, on_boundary: on_boundary, derivative_order=1, component=0)

        return dde.data.PDE(
            geom,
            self.pde_residual,
            [bc_x, bc_xd, bc_y, bc_yd],
            num_domain=self.num_domain,
            num_boundary=self.num_boundary,
            train_distribution=self.train_distribution,
            num_test=self.num_test,
        )


    def ref_data(self):

        if not os.path.exists(self.ref_path):

            x_dim, y_dim = 128, 128
            x = np.linspace(self.x_min, self.x_max, x_dim).reshape(x_dim, 1)
            y = np.linspace(self.y_min, self.y_max, y_dim).reshape(y_dim, 1)
            usol = np.zeros((x_dim, y_dim))
            for i in range(x_dim):
                for j in range(y_dim):
                    usol[i, j] = np.sin(self.m1 * x[i, 0]) * np.sin(self.m2 * y[j, 0])
            np.savez(self.ref_path, x=x, y=y, usol=usol)
            print(f"[helmholtz] Reference solution saved to '{self.ref_path}'.")

        data = np.load(self.ref_path)
        y_arr, x_arr, exact = data["y"], data["x"], data["usol"].T
        xx, yy = np.meshgrid(x_arr, y_arr)
        X = np.vstack((np.ravel(xx), np.ravel(yy))).T   # shape (N, 2): columns [x, y]
        u = exact.flatten()[:, None]                    # shape (N, 1)
        return X, u


class HelmholtzHC(CauchyProblemHC, Helmholtz):
    """
    Helmholtz with hard periodic boundary conditions in both axes.

    Periodicity on the torus [0, 2π)^2 is enforced by a Fourier feature
    transform with explicit harmonics on each axis,
        [cos(k*x), sin(k*x) for k = 1..4,  cos(k*y), sin(k*y) for k = 1..4]
    (ω = 1 because each side spans exactly 2π), so the network is periodic in
    x and y by construction (value and derivative).
    """

    n_harmonics = 4        # harmonics k = 1..4 per axis (≥ max(m_1, m_2))

    def feature_transform(self, x):

        x_, y_ = x[:, 0:1], x[:, 1:2]
        feats = []
        for k in range(1, self.n_harmonics + 1):
            feats.append(torch.cos(k * x_))
            feats.append(torch.sin(k * x_))
        for k in range(1, self.n_harmonics + 1):
            feats.append(torch.cos(k * y_))
            feats.append(torch.sin(k * y_))
        return torch.cat(feats, dim=1)


    def output_transform(self, x, y):

        return y


    def apply_constraints(self, net):

        net.apply_feature_transform(self.feature_transform)
        return net


    def embed_features(self, X):

        return self.feature_transform(X)


    def pde_data(self) -> dde.data.PDE:

        geom = dde.geometry.Rectangle([self.x_min, self.y_min], [self.x_max, self.y_max])
        return dde.data.PDE(
            geom,
            self.pde_residual,
            [],
            num_domain=self.num_domain,
            num_boundary=0,
            train_distribution=self.train_distribution,
            num_test=self.num_test,
        )
