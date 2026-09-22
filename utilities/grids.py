"""
Six kinds of grid, each with its own seed:

    certification X_certification, certifies a replica as it is trained.
    ranking       X_ranking, ranks the candidates under the physics score.
    greedy        X_greedy, scores greedy-soup accept/reject decisions.
    tasting       X_tasting, reports the soups; drawn with a different seed.
    activation    X_activation, feeds `GitRebasin.align_AM`'s activation matching.
    ref           X_ref, the reference solution's own points, for the L2 error.
"""
import libraries.deepxde as dde

from equations.cauchy_problem import CauchyProblemHC
from .sampling import sample_eval_points
from configuration import file_names as fnames
from configuration.hyperparameters import (
    SAMPLING_DISTRIBUTION,
    NUM_PDE_RANKING, NUM_BC_RANKING, NUM_IC_RANKING,
    NUM_PDE_GREEDY, NUM_BC_GREEDY, NUM_IC_GREEDY,
    NUM_PDE_TASTING, NUM_BC_TASTING, NUM_IC_TASTING,
    NUM_PDE_ACTIVATION, NUM_BC_ACTIVATION, NUM_IC_ACTIVATION,
    NUM_PDE_CERTIFICATION, NUM_BC_CERTIFICATION, NUM_IC_CERTIFICATION,
)
from configuration.determinism import (
    RANKING_SEED, GREEDY_SEED, TASTING_SEED, ACTIVATION_SEED, CERTIFICATION_SEED,
)

# Dictionary defining the grids
_GRID_SPECS = {
    fnames.RANKING_GRID:       (NUM_PDE_RANKING, NUM_BC_RANKING, NUM_IC_RANKING, RANKING_SEED),
    fnames.GREEDY_GRID:        (NUM_PDE_GREEDY, NUM_BC_GREEDY, NUM_IC_GREEDY, GREEDY_SEED),
    fnames.TASTING_GRID:       (NUM_PDE_TASTING, NUM_BC_TASTING, NUM_IC_TASTING, TASTING_SEED),
    fnames.ACTIVATION_GRID:    (NUM_PDE_ACTIVATION, NUM_BC_ACTIVATION, NUM_IC_ACTIVATION, ACTIVATION_SEED),
    fnames.CERTIFICATION_GRID: (NUM_PDE_CERTIFICATION, NUM_BC_CERTIFICATION, NUM_IC_CERTIFICATION, CERTIFICATION_SEED),
}


def _do_i_need_you(problem, num_bc, num_ic):
    """
    Drops the blocks a problem carries no loss term for: both conditions in
    hard-constraint problems, which hold exactly by construction, and the
    initial condition in stationary ones, which have no time axis to sample
    it from.
    """
    if isinstance(problem, CauchyProblemHC):
        return None, None
    return num_bc, (None if problem.is_stationary else num_ic)


def build_grid(problem, kind) -> dict:
    """
    Samples a fixed point grid's points.

    Args:
        problem: The already-built Cauchy problem to sample from.
        kind: Grid kind, one of `fnames.RANKING_GRID`, `fnames.GREEDY_GRID`,
            `fnames.TASTING_GRID`, `fnames.ACTIVATION_GRID`,
            `fnames.CERTIFICATION_GRID`.

    Returns:
        A dict containing the grid and meta information.
    """
    num_pde, num_bc, num_ic, seed = _GRID_SPECS[kind]
    num_bc, num_ic = _do_i_need_you(problem, num_bc, num_ic)

    dde.config.set_random_seed(seed)
    X_pde, X_bc, X_ic, u_ic = sample_eval_points(
        problem,
        num_pde=num_pde,
        num_bc=num_bc,
        num_ic=num_ic,
        random=SAMPLING_DISTRIBUTION,
    )

    return dict(
        X_pde=X_pde, X_bc=X_bc, X_ic=X_ic, u_ic=u_ic,
        seed=seed, num_pde=num_pde, num_bc=num_bc, num_ic=num_ic, random=SAMPLING_DISTRIBUTION,
    )
