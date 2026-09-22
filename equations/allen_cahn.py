"""
Allen–Cahn Equation
───────────────────────────────────────────────────────────────────────────
PDE:   u_t − 0.0001*u_xx + 5*u^3 − 5*u = 0,   x ∈ [−1, 1],  t ∈ [0, 1]
BC:    periodic in x     (value and x-derivative)
IC:    u(0, x) = x^2*cos(π*x)

Variant of Raissi et al. (2019), chosen to match their reference data.
───────────────────────────────────────────────────────────────────────────

Reference data: equations/solutions/AC.mat
    Downloaded on first use from
    https://raw.githubusercontent.com/maziarraissi/PINNs/master/main/Data/AC.mat
    (only if the file is missing). Contains:
        x  : (1, Nx)    — spatial points
        tt : (1, Nt)    — time instants
        uu : (Nx, Nt)   — real exact solution

DeepXDE loss term ordering (soft-constraint version, 4 terms total):
    [0]  PDE residual
    [1]  PeriodicBC u   (value)
    [2]  PeriodicBC u   (x-derivative)
    [3]  IC  u(x,0) = x^2*cos(π*x)
"""

from .cauchy_problem import CauchyProblem, CauchyProblemHC
import libraries.deepxde as dde
from libraries.deepxde.backend import torch
import numpy as np
import os
import urllib.request
import scipy

class AllenCahn(CauchyProblem):

    d     = 0.0001   # diffusion coefficient
    x_min = -1.0
    x_max =  1.0
    t_min =  0.0
    t_max =  1.0

    _ref_url = "https://raw.githubusercontent.com/maziarraissi/PINNs/master/main/Data/AC.mat"


    def __init__(
        self,
        num_domain: int,
        num_boundary: int,
        num_test: int,
        train_distribution: str = "LHS",
        num_initial: int = None,
        ref_path: str = "equations/solutions/AC.mat",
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
        return du_t - self.d * du_xx + 5.0 * u ** 3 - 5.0 * u


    def boundary_residual(self, X, u):
        """
        Periodic BC residual for the physics score.

        The periodic conditions relate the left edge (x=x_min) to the right
        edge (x=x_max) at the same t, so they are not pointwise. The pairing
        is carried by the row order of `X`: the first half are the left points
        and the second half the matching right points (see
        `eval_boundary_points`). Returns the value and x-derivative gaps, as a
        list of (M, 1) residuals.
        """
        m = u.shape[0] // 2
        u_x = dde.grad.jacobian(u, X, i=0, j=0)
        return [u[:m] - u[m:], u_x[:m] - u_x[m:]]


    def eval_boundary_points(self, geom, num_bc, random="LHS"):
        """
        Samples `num_bc` paired periodic boundary points: `num_bc` left
        points (x=x_min) stacked over their matching right points (x=x_max)
        at the same t, so `boundary_residual` can read the pairing off the
        row order.
        """
        t = np.random.uniform(self.t_min, self.t_max, size=(num_bc, 1))
        left  = np.hstack([np.full((num_bc, 1), self.x_min), t])
        right = np.hstack([np.full((num_bc, 1), self.x_max), t])
        return np.vstack([left, right])


    def pde_data(self) -> dde.data.TimePDE:

        geom = dde.geometry.Interval(self.x_min, self.x_max)
        timedomain = dde.geometry.TimeDomain(self.t_min, self.t_max)
        geomtime = dde.geometry.GeometryXTime(geom, timedomain)

        bc_u  = dde.icbc.PeriodicBC(geomtime, 0, lambda _, on_boundary: on_boundary, derivative_order=0, component=0)
        bc_ux = dde.icbc.PeriodicBC(geomtime, 0, lambda _, on_boundary: on_boundary, derivative_order=1, component=0)

        ic = dde.icbc.IC(
            geomtime,
            lambda x: x[:, 0:1] ** 2 * np.cos(np.pi * x[:, 0:1]),   # u(x,0) = x^2*cos(π*x)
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
        """
        Load AC.mat and return (X, u) for evaluation, downloading the file on
        first use if it is missing.

        AC.mat contains:
            x  : (1, Nx)    — spatial points
            tt : (1, Nt)    — time instants
            uu : (Nx, Nt)   — real exact solution

        Returns
        -------
        X : (N, 2)   columns [x, t]
        u : (N, 1)   solution values
        """
        if not os.path.exists(self.ref_path):
            os.makedirs(os.path.dirname(self.ref_path), exist_ok=True)
            urllib.request.urlretrieve(self._ref_url, self.ref_path)
            print(f"[allen_cahn] Reference solution downloaded to '{self.ref_path}'.")

        data = scipy.io.loadmat(self.ref_path)
        t_arr = data["tt"].flatten()      # (Nt,)
        x_arr = data["x"].flatten()       # (Nx,)
        usol = data["uu"]                 # (Nx, Nt)

        xx, tt = np.meshgrid(x_arr, t_arr)            # (Nt, Nx)
        X = np.vstack([xx.ravel(), tt.ravel()]).T     # (N, 2)
        u = usol.T.ravel()[:, None]                   # (N, 1)
        return X, u


class AllenCahnHC(CauchyProblemHC, AllenCahn):

    def output_transform(self, x, y):
        x_, t_ = x[:, 0:1], x[:, 1:2]
        ic = x_ ** 2 * torch.cos(np.pi * x_)
        return ic + t_ * (1.0 - x_ ** 2) * y
