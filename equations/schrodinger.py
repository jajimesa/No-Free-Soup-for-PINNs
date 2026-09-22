"""
Nonlinear Schrödinger Equation (NLS)
───────────────────────────────────────────────────────────────────────────
PDE (real-valued system):
    h_t + 0.5*v_xx + (h^2+v^2)*v = 0
    v_t − 0.5*h_xx − (h^2+v^2)*h = 0

where  u(x,t) = h(x,t) + i*v(x,t)  is the complex solution.
DeepXDE only works with real numbers, so the network predicts [h, v].

Domain:
    x ∈ [−5, 5],   t ∈ [0, π/2]

Boundary conditions: PERIODIC in x
    h(−5,t) = h(5,t),   h_x(−5,t) = h_x(5,t)
    v(−5,t) = v(5,t),   v_x(−5,t) = v_x(5,t)

Initial condition:
    h(x,0) =  2*sech(x)
    v(x,0) =  0
───────────────────────────────────────────────────────────────────────────
    
Reference data: NLS.mat
    Available at:
    https://github.com/maziarraissi/PINNs/blob/master/main/Data/NLS.mat

DeepXDE loss term ordering (8 terms total):
    [0]  PDE residual h
    [1]  PDE residual v
    [2]  PeriodicBC h   (value)
    [3]  PeriodicBC h   (x-derivative)
    [4]  PeriodicBC v   (value)
    [5]  PeriodicBC v   (x-derivative)
    [6]  IC  h(x,0) = 2*sech(x)
    [7]  IC  v(x,0) = 0
"""

from .cauchy_problem import CauchyProblem, CauchyProblemHC
import libraries.deepxde as dde
from libraries.deepxde.backend import torch
import numpy as np
import scipy

class SchrodingerNL(CauchyProblem):

    x_min = -5.0
    x_max = 5.0
    t_min = 0.0
    t_max = np.pi / 2.0

    num_domain   = 20_000
    num_boundary = 50
    num_initial  = 50


    def __init__(
        self,
        num_domain: int = num_domain,
        num_boundary: int = num_boundary,
        num_test: int = None,
        train_distribution: str = "LHS",
        num_initial: int = num_initial,
        ref_path: str = "equations/solutions/NLS.mat",
    ):
        super().__init__(num_domain, num_boundary, num_test, train_distribution, num_initial, ref_path)


    @property
    def n_outputs(self) -> int:
        return 2

    @property
    def output_names(self) -> list[str]:
        return ["h", "v"]

    @property
    def is_complex(self) -> bool:
        return True

    def pde_residual(self, X, u):
        """
        NLS system expressed in real variables for DeepXDE.
        u[:, 0:1] = h  (real part)
        u[:, 1:2] = v  (imaginary part)
        Returns a list of two residuals: [res_h, res_v].
        """
        h, v = u[:, 0:1], u[:, 1:2]

        h_t  = dde.grad.jacobian(u, X, i=0, j=1)
        v_t  = dde.grad.jacobian(u, X, i=1, j=1)
        h_xx = dde.grad.hessian(u, X, component=0, i=0, j=0)
        v_xx = dde.grad.hessian(u, X, component=1, i=0, j=0)

        intensity = h ** 2 + v ** 2    # |u|^2

        res_h = h_t + 0.5 * v_xx + intensity * v
        res_v = v_t - 0.5 * h_xx - intensity * h

        return [res_h, res_v]


    def boundary_residual(self, X, u):

        m = u.shape[0] // 2
        h, v = u[:, 0:1], u[:, 1:2]
        h_x = dde.grad.jacobian(u, X, i=0, j=0)
        v_x = dde.grad.jacobian(u, X, i=1, j=0)
        return [h[:m] - h[m:], h_x[:m] - h_x[m:],
                v[:m] - v[m:], v_x[:m] - v_x[m:]]


    def eval_boundary_points(self, geom, num_bc, random="LHS"):

        t = np.random.uniform(self.t_min, self.t_max, size=(num_bc, 1))
        left  = np.hstack([np.full((num_bc, 1), self.x_min), t])
        right = np.hstack([np.full((num_bc, 1), self.x_max), t])
        return np.vstack([left, right])


    def pde_data(self) -> dde.data.TimePDE:

        geom = dde.geometry.Interval(self.x_min, self.x_max)
        timedomain = dde.geometry.TimeDomain(self.t_min, self.t_max)
        geomtime = dde.geometry.GeometryXTime(geom, timedomain)

        bc_h  = dde.icbc.PeriodicBC(geomtime, 0, lambda _, on_boundary: on_boundary, derivative_order=0, component=0)
        bc_hx = dde.icbc.PeriodicBC(geomtime, 0, lambda _, on_boundary: on_boundary, derivative_order=1, component=0)
        bc_v  = dde.icbc.PeriodicBC(geomtime, 0, lambda _, on_boundary: on_boundary, derivative_order=0, component=1)
        bc_vx = dde.icbc.PeriodicBC(geomtime, 0, lambda _, on_boundary: on_boundary, derivative_order=1, component=1)

        ic_h = dde.icbc.IC(
            geomtime,
            lambda x: 2.0 / np.cosh(x[:, 0:1]),
            lambda _, on_initial: on_initial,
            component=0
        )

        ic_v = dde.icbc.IC(
            geomtime,
            lambda x: np.zeros_like(x[:, 0:1]),
            lambda _, on_initial: on_initial,
            component=1
        )

        return dde.data.TimePDE(
            geomtime,
            self.pde_residual,
            [bc_h, bc_hx, bc_v, bc_vx, ic_h, ic_v],
            num_domain=self.num_domain,
            num_boundary=self.num_boundary,
            num_initial=self.num_initial,
            train_distribution=self.train_distribution,
            num_test=self.num_test,
        )


    def ref_data(self):
        """
        Load NLS.mat and return (X, u) for evaluation.

        NLS.mat contains:
            tt : (1, Nt)    — time instants
            x  : (1, Nx)    — spatial points
            uu : (Nx, Nt)   — complex exact solution  u = h + i*v

        Returns
        -------
        X : (N, 2)   columns [x, t]
        u : (N, 2)   columns [h, v]  (real and imaginary parts)
        """
        data = scipy.io.loadmat(self.ref_path)
        t_arr = data["tt"].flatten()      # (Nt,)
        x_arr = data["x"].flatten()      # (Nx,)
        usol = data["uu"]             # (Nx, Nt) complex

        xx, tt = np.meshgrid(x_arr, t_arr)            # (Nt, Nx)
        X = np.vstack([xx.ravel(), tt.ravel()]).T     # (N, 2)
        h = usol.real.T.ravel()[:, None]              # (N, 1)
        v = usol.imag.T.ravel()[:, None]              # (N, 1)
        u = np.hstack([h, v])                         # (N, 2)
        return X, u


class SchrodingerNLHC(CauchyProblemHC, SchrodingerNL):
    """
    NLS with hard initial and periodic boundary conditions.

    Periodicity in x is enforced by a Fourier feature transform
    [cos(ωx), sin(ωx), t] (ω = 2π/(x_max − x_min)), so the network is periodic
    in x by construction (value and x-derivative).
    """

    omega = 2.0 * np.pi / (SchrodingerNL.x_max - SchrodingerNL.x_min)

    def feature_transform(self, x):

        x_, t_ = x[:, 0:1], x[:, 1:2]
        return torch.cat(
            [torch.cos(self.omega * x_), torch.sin(self.omega * x_), t_], dim=1
        )

    def output_transform(self, x, y):

        x_, t_ = x[:, 0:1], x[:, 1:2]
        h = 2.0 / torch.cosh(x_) + t_ * y[:, 0:1]
        v = t_ * y[:, 1:2]
        return torch.cat([h, v], dim=1)

    def apply_constraints(self, net):

        net.apply_feature_transform(self.feature_transform)
        net.apply_output_transform(self.output_transform)
        return net

    def embed_features(self, X):

        return self.feature_transform(X)