"""
Post-hoc evaluation of trained candidates and of the soups built from them:
the physics score and oracle L2 error computed on the fixed point grids
built by `utilities/grids.py`.
"""
import numpy as np

from equations.cauchy_problem import CauchyProblem


def physics_score(problem: CauchyProblem, model, points) -> dict:
    """
    Sum of every term of the training loss, with unit weights, evaluated on
    held-out points:

        physics_score = L_pde + L_bc + L_ic

    where

        L_pde = mean( pde_residual(X_pde, u(X_pde))^2 )
        L_bc  = mean( boundary_residual(X_bc, u(X_bc))^2 )
        L_ic  = mean( (u(X_ic) - u_ic)^2 )

    Hard-constraint problems carry no L_bc / L_ic, so

        physics_score = L_pde

    Note: A residual operator that returns several arrays instead of one (e.g. a
    periodic boundary condition's two paired faces, or a complex PDE's
    real/imaginary parts) is several loss terms, not one large one: deepxde
    sums their MSEs independently, and so does this function.

    Args:
        problem: Cauchy problem supplying the residual operators.
        model: A `dde.Model`.
        points: The (X_pde, X_bc, X_ic, u_ic) tuple of a physics grid, with
            the blocks the problem has no term for left as None.

    Returns:
        A dict with the scalar `physics_score` and its addends `l_pde`,
        `l_bc`, `l_ic` (None where the problem carries no such term).
    """
    X_pde, X_bc, X_ic, u_ic = points

    l_pde = _mean_squared_error(model.predict(X_pde, operator=problem.pde_residual))

    l_bc = None
    if X_bc is not None:
        residual = model.predict(X_bc, operator=problem.boundary_residual)
        l_bc = _mean_squared_error(residual)

    l_ic = None
    if X_ic is not None:
        residual = problem.initial_residual(model.predict(X_ic), u_ic)
        l_ic = _mean_squared_error(residual)

    total = l_pde + (l_bc if l_bc is not None else 0.0) + (l_ic if l_ic is not None else 0.0)

    return {"physics_score": total, "l_pde": l_pde, "l_bc": l_bc, "l_ic": l_ic}


def _mean_squared_error(residual) -> float:
    """
    Mean of the squared entries of a residual, over every point and output
    component: mean(residual^2). A list/tuple of residual arrays is several
    loss terms, so this sums their individual means rather than pooling them
    into one array first.

    Args:
        residual: An array, or a list/tuple of arrays, as returned by a
            `CauchyProblem` residual operator.

    Returns:
        The scalar sum described above.
    """
    if isinstance(residual, (list, tuple)):
        return sum(_mean_squared_error(term) for term in residual)
    residual = np.asarray(residual, dtype=np.float64)   # IMPORTANT: float64
    return float(np.mean(residual ** 2))


def l2_norm(residual) -> float:
    """
    L2 norm of a residual, or of several residual terms summed by term.

    Args:
        residual: An array, or a list/tuple of arrays.

    Returns:
        The scalar norm described above.
    """
    if isinstance(residual, (list, tuple)):
        return sum(l2_norm(term) for term in residual)
    residual = np.asarray(residual, dtype=np.float64)
    return float(np.linalg.norm(residual))


def linfinity_norm(residual) -> float:
    """
    L-oo (infinity) norm of a residual, or of several residual terms taken
    by the max over them.

    Args:
        residual: An array, or a list/tuple of arrays.

    Returns:
        The scalar norm described above.
    """
    if isinstance(residual, (list, tuple)):
        return max(linfinity_norm(term) for term in residual)
    residual = np.asarray(residual, dtype=np.float64)
    return float(np.max(np.abs(residual)))


def l2_relative_error(u_ref, u_pred) -> float:
    """
    Relative L2 error of a prediction against the reference solution:

        l2_relative_error = ||u_ref - u_pred||_L2 / ||u_ref||_L2

    ||.||_L2 is the L2 norm over every reference point *and* every output
    component together (e.g. Schrodinger's real/imaginary parts, or a
    Navier-Stokes velocity's components, all enter the same single norm) --
    it is one scalar, never split by component. On a grid dense enough for
    the sum to approximate the integral the norm is really defined by,

        ||f||_L2 = sqrt( integral ||f(x)||^2 dx )  ~=  sqrt( sum_i ||f(x_i)||^2 )

    the same grid appears above and below, so the discretisation's implicit
    cell measure cancels in the ratio and never needs to be known.

    Args:
        u_ref: Reference solution, shape (N, n_outputs).
        u_pred: Predicted solution, same shape.

    Returns:
        The scalar relative L2 error.
    """
    return float(np.linalg.norm(u_ref - u_pred) / np.linalg.norm(u_ref))


def per_component_l2_relative_error(u_ref, u_pred) -> np.ndarray:
    """
    Relative L2 error of each output component on its own:

        per_component[k] = ||u_ref[:, k] - u_pred[:, k]||_L2 / ||u_ref[:, k]||_L2

    Unlike `l2_relative_error`, each component gets its own norm instead of
    one norm pooled over all of them. Only meant for the solution plots'
    per-component breakdown.

    Args:
        u_ref: Reference solution, shape (N, n_outputs).
        u_pred: Predicted solution, same shape.

    Returns:
        Array of shape (n_outputs,).
    """
    return np.linalg.norm(u_ref - u_pred, axis=0) / np.linalg.norm(u_ref, axis=0)
