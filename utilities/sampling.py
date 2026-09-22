import libraries.deepxde as dde
import numpy as np

from equations.cauchy_problem import CauchyProblem


def count_collocation_points(data):
    """
    Splits `data.train_x_all` into domain, boundary and initial point
    counts.

    Args:
        data: A dde PDE/TimePDE data object.

    Returns:
        A tuple (num_pde, num_bc, num_ic) of domain, boundary and initial
        point counts.
    """
    total = data.train_x_all.shape[0]
    num_bc = getattr(data, "num_boundary", 0) or 0
    num_ic = getattr(data, "num_initial", 0) or 0
    num_pde = total - num_bc - num_ic
    return num_pde, num_bc, num_ic


def sample_eval_points(
    problem: CauchyProblem,
    num_pde: int,
    num_bc: int = None,
    num_ic: int = None,
    random: str = "LHS",
    rar: bool = False,
    model: dde.Model = None,
):
    """
    Samples held-out evaluation points from the problem's geometry.

    Args:
        problem: Cauchy problem to sample from.
        num_pde: Number of domain points to sample.
        num_bc: Number of boundary points to sample; leave as None to skip
            boundary sampling (e.g. hard-constraint problems, whose BC is
            satisfied exactly).
        num_ic: Number of initial-condition points; only applies to
            evolutionary problems, leave as None for stationary ones and
            for hard-constraint problems.
        random: Sampling distribution.
        rar: If True, X_pde is picked by residual instead of uniformly.
        model: Model to evaluate the residual against; required when
            `rar` is True.

    Returns:
        A tuple (X_pde, X_bc, X_ic, u_ic); X_bc is None when `num_bc` is
        None, and X_ic/u_ic are None when `num_ic` is None.
    """
    
    def _evaluate_ic(bcs, X_ic: np.ndarray) -> np.ndarray:
        """
        Evaluates every initial condition in `bcs` at `X_ic`, returning an
        array of shape (len(X_ic), n_outputs) with each IC's values placed
        into its component column.
        """
        ics = [bc for bc in bcs if isinstance(bc, dde.icbc.IC)]
        if not ics:
            raise ValueError("No dde.icbc.IC found in problem.pde_data().bcs")

        n_outputs = max(ic.component for ic in ics) + 1
        u_ic = np.zeros((X_ic.shape[0], n_outputs))
        for ic in ics:
            values = dde.utils.to_numpy(ic.func(X_ic, 0, X_ic.shape[0], None))
            u_ic[:, ic.component:ic.component + 1] = values
        return u_ic

    from .persistence import silence
    with silence():
        data = problem.pde_data()
    geom = data.geom

    if rar:
        if model is None:
            raise ValueError("model is required when rar=True")
        _, X_pde = rar_g(model, geom, data.pde, num_pde, random=random)
    else:
        X_pde = geom.random_points(num_pde, random=random)

    X_bc = problem.eval_boundary_points(geom, num_bc, random=random) if num_bc is not None else None

    if num_ic is None:
        return X_pde, X_bc, None, None

    X_ic = geom.random_initial_points(num_ic, random=random)
    u_ic = _evaluate_ic(data.bcs, X_ic)
    return X_pde, X_bc, X_ic, u_ic


def rar_g(
    model: dde.Model,
    geom, pde_residual,
    n_samples: int,
    random: str = "LHS"
    ):
    """
    *Residual Adaptive Resampling with Greed*: draws candidate domain
    points and keeps the ones with the largest absolute PDE residual under
    `model`.

    Args:
        model: Model to evaluate the residual against.
        geom: Domain geometry to sample candidate points from.
        pde_residual: PDE operator to evaluate the residual with.
        n_samples: Number of points to keep; `n_samples * 3` candidates
            are drawn.
        random: Sampling distribution.

    Returns:
        A tuple (error, X_new): the residual norm of every candidate, and
        the kept points.
    """
    X = geom.random_points(n=n_samples * 3, random=random)
    F = model.predict(X, operator=pde_residual)  # Returns the operator output, not the nn
    if isinstance(F, (list, tuple)):
        F = np.concatenate(F, axis=1)            # multi-component residual (e.g. [res_h, res_v])
    error = np.linalg.norm(np.asarray(F).reshape(len(X), -1), axis=1)   # one scalar per candidate

    top_idx = np.argpartition(error, -n_samples)[-n_samples:]   # Keep the top points according to error
    X_new = X[top_idx]

    return error, X_new             # Return for debugging
