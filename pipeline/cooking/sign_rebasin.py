import os
os.environ["DDE_BACKEND"] = "pytorch"

import warnings

import matplotlib
matplotlib.use("Agg")
import libraries.deepxde as dde

from equations.cauchy_problem import CauchyProblemHC
from utilities.aligner_pleas import SignRebasin
from utilities.soup_maker import SoupMaker
from utilities.grids import build_grid
from utilities.persistence import (
    find_checkpoints, load_state_dicts, load_ranking, load_grid,
    load_ingredients, resolve_ingredient, AveragingArtifacts, GridCache, save_state_dict,
)
from utilities.plot import build_plot_title
from utilities.entrypoint import env_str, validate_run_params
from configuration import file_names as fnames
from configuration import regimes
from configuration.architectures import ARCHITECTURES, PROBLEMS
from configuration.hyperparameters import (
    ACTIVATION, INITIALISER,
    NUM_PDE_TRAINING, NUM_BC_TRAINING, NUM_IC_TRAINING, NUM_TEST, SAMPLING_DISTRIBUTION,
)
from configuration.determinism import WM_SEED, GLOBAL_RNG_SEED

dde.config.set_random_seed(GLOBAL_RNG_SEED)


#####################################################
TRAINING_REGIME = "independent"
PROBLEM         = "burgers"
ARCH            = "A2"

RUN_UNIFORM_WM = True
RUN_GREEDY_WM  = True
RUN_UNIFORM_AM = True
RUN_GREEDY_AM  = True
#####################################################

TRAINING_REGIME = env_str("PINN_TRAINING_REGIME", TRAINING_REGIME)
PROBLEM         = env_str("PINN_PROBLEM", PROBLEM)
ARCH            = env_str("PINN_ARCH", ARCH)

validate_run_params(PROBLEM, ARCH, training_regime=TRAINING_REGIME)


def _log(soup_type, ranking_criterion, k_sweep, seeds, name):
    print(f"[SIGN-REBASIN] soup_regime={regimes.SOUP_REGIME_SIGNREBASIN} soup_type={soup_type} ranking_criterion={ranking_criterion} k_sweep={k_sweep} seeds={seeds} -> {name}")


# Setting up the problem (equation + architecture)...
is_hc = issubclass(PROBLEMS[PROBLEM], CauchyProblemHC)
num_boundary = 0 if is_hc else NUM_BC_TRAINING
num_initial  = 0 if is_hc else NUM_IC_TRAINING

problem = PROBLEMS[PROBLEM](
    num_domain=NUM_PDE_TRAINING,
    num_boundary=num_boundary,
    num_initial=num_initial,
    num_test=NUM_TEST,
    train_distribution=SAMPLING_DISTRIBUTION,
)

architecture = ARCHITECTURES[ARCH]

# Reading back the ranking if already computed...
ranked_rows = load_ranking(TRAINING_REGIME, PROBLEM, ARCH)
if not ranked_rows:
    warnings.warn(
        f"[SIGN-REBASIN] No ranking for {TRAINING_REGIME}/{PROBLEM}/{ARCH} in outputs/ingredients/ranking.csv; "
        f"run pipeline/selection/ranking.py first. Skipping."
    )
    raise SystemExit(0)

by_physics = sorted(ranked_rows, key=lambda row: row["rank_physics"])
by_l2 = sorted(ranked_rows, key=lambda row: row["rank_l2"])
N_ingredients = len(ranked_rows)

# Seeds are metadata now; directories are addressed by ingredient index...
seed_to_ingredient = {row["seed"]: row["ingredient"] for row in load_ingredients(TRAINING_REGIME, PROBLEM, ARCH)}

# Creating the aligner and the soup factory...
aligner = SignRebasin(
    problem=problem,
    layer_sizes=architecture,
    activation=ACTIVATION,
    initialiser=INITIALISER,
)
soup_maker = SoupMaker(
    problem=problem,
    layer_sizes=architecture,
    activation=ACTIVATION,
    initialiser=INITIALISER,
)

title = build_plot_title(TRAINING_REGIME, PROBLEM, ARCH)

# Building/loading the greedy grid (X_greedy), scores each accept/reject step...
if RUN_GREEDY_WM or RUN_GREEDY_AM:
    greedy_grid_path = fnames.grid_npz(fnames.GREEDY_GRIDS_ROOT, PROBLEM)
    if not os.path.isfile(greedy_grid_path):
        X_greedy = build_grid(problem, fnames.GREEDY_GRID)
        GridCache(fnames.GREEDY_GRIDS_ROOT).save_grid(problem, **X_greedy)
    else:
        X_greedy = load_grid(greedy_grid_path)
    greedy_points = (X_greedy["X_pde"], X_greedy["X_bc"], X_greedy["X_ic"], X_greedy["u_ic"])

# Building/loading the activation grid (X_activation), feeds align_AM...
if RUN_UNIFORM_AM or RUN_GREEDY_AM:
    activation_grid_path = fnames.grid_npz(fnames.ACTIVATION_GRIDS_ROOT, PROBLEM)
    if not os.path.isfile(activation_grid_path):
        X_activation = build_grid(problem, fnames.ACTIVATION_GRID)
        GridCache(fnames.ACTIVATION_GRIDS_ROOT).save_grid(problem, **X_activation)
    else:
        X_activation = load_grid(activation_grid_path)
    activation_points = (
        X_activation["X_pde"], X_activation["X_bc"], X_activation["X_ic"], X_activation["u_ic"]
    )

# Aligning first, then preparing the soup (uniform and greedy recipes)...
for method_name, soup_stem, alignment, align_fn, run_uniform, run_greedy in (
    ("WM", fnames.SIGNREBASIN_WM_SOUP_STEM, regimes.WEIGHT_MATCHING,
     lambda th, thp: aligner.align_WM(th, thp, seed=WM_SEED), RUN_UNIFORM_WM, RUN_GREEDY_WM),
    ("AM", fnames.SIGNREBASIN_AM_SOUP_STEM, regimes.ACTIVATION_MATCHING,
     lambda th, thp: aligner.align_AM(th, thp, activation_points), RUN_UNIFORM_AM, RUN_GREEDY_AM),
):
    if not (run_uniform or run_greedy):
        continue

    uniform_artifacts = AveragingArtifacts(
        fnames.sign_rebasin_soups_dir(TRAINING_REGIME, PROBLEM, ARCH, regimes.SOUP_TYPE_UNIFORM, alignment)
    ) if run_uniform else None
    greedy_artifacts = AveragingArtifacts(
        fnames.sign_rebasin_soups_dir(TRAINING_REGIME, PROBLEM, ARCH, regimes.SOUP_TYPE_GREEDY, alignment)
    ) if run_greedy else None

    # Skip whatever is already computed so a partial (killed/resumed) run doesn't redo it...
    do_uniform = run_uniform and not uniform_artifacts.is_done()
    do_greedy = run_greedy and not greedy_artifacts.is_done()
    if not do_uniform and not do_greedy:
        print(f"[SIGN-REBASIN] method={method_name}: already computed, skipping.")
        continue

    for criterion, ranking in (
        (regimes.RANKING_CRITERION_PHYSICS, by_physics),
        (regimes.RANKING_CRITERION_L2, by_l2),
    ):
        # Loading all N state dicts in ranking order, once...
        seeds_all = [row["seed"] for row in ranking]
        model_paths = [
            resolve_ingredient(TRAINING_REGIME, PROBLEM, ARCH, seed_to_ingredient[s])["ckpt_path"]
            for s in seeds_all
        ]
        checkpoints = find_checkpoints(model_paths)
        state_dicts = load_state_dicts(checkpoints)

        # Anchoring to the best; aligning the rest against it, once...
        theta_anchor = state_dicts[0]
        theta_anchor_cpu = {k: v.cpu() for k, v in theta_anchor.items()}
        aligned_all = [theta_anchor_cpu] + [align_fn(theta_anchor, sd) for sd in state_dicts[1:]]
        print(
            f"[SIGN-REBASIN] method={method_name} criterion={criterion}: "
            f"aligned N-1={len(state_dicts) - 1} dicts to seed={seeds_all[0]}"
        )

        # Persisting every seed's aligned dict (anchor included) for reuse...
        aligned_dir = fnames.sign_rebasin_aligned_dir(TRAINING_REGIME, PROBLEM, ARCH, alignment)
        for seed, aligned_sd in zip(seeds_all, aligned_all):
            save_state_dict(aligned_sd, fnames.aligned_ckpt(aligned_dir, criterion, seed))

        #────────────────────────────────────────────────────────────────────────────────────────
        # Uniform soup (w_i = 1/k)
        #   - Swept over k = 1,...,N candidates
        #   - **Sorted by criterion** = Physics Score or L2 relative error
        # -------------------------------------------------------------
        # *Recipe*:
        #   *Input*: Set {C_1, ..., C_k} of ingredients, **not necessarily sorted in any way**.
        #   return average(ingredients)
        #────────────────────────────────────────────────────────────────────────────────────────
        if do_uniform:
            for k in range(1, N_ingredients + 1):
                seeds = seeds_all[:k]
                sds = aligned_all[:k]

                # Creating the soup...
                model = soup_maker.uniform_soup(sds, compiled=True)

                # Saving...
                tag = fnames.sweep_tag(regimes.SOUP_TYPE_UNIFORM, criterion, k)
                name = fnames.soup_name(soup_stem, tag)
                model_label = f"{regimes.SOUP_REGIME_SIGNREBASIN}/{regimes.SOUP_TYPE_UNIFORM}/{alignment}"
                uniform_artifacts.save_all(problem, model, name, model_label, title=title)

                _log(regimes.SOUP_TYPE_UNIFORM, criterion, k, seeds, name)

        #────────────────────────────────────────────────────────────────────────────────────────────────
        # Greedy soup
        #   - Swept over k = 1,...,N candidates
        #   - Sorted by criterion = Physics Score or L2 relative error
        #   - Ingredients added iif do not worsen the soup
        # -------------------------------------------------------------
        # *Recipe*:
        #   *Input*: Potential {C_1, ..., C_k} ingredients sorted in decreasing order of `criterion`
        #   where `criterion` is `physics_score` or `l2_relative_error`.
        #   ingredients <- {}
        #   for i=1 to k do
        #       if `criterion`(average(ingredients ∪ {C_i})) >= `criterion`(average(ingredients)) then
        #           ingredients <- ingredients ∪ {C_i}
        #   return average(ingredients)
        #────────────────────────────────────────────────────────────────────────────────────────────────
        if do_greedy:
            for k in range(1, N_ingredients + 1):
                seeds = seeds_all[:k]
                sds = aligned_all[:k]

                # Creating the soup...
                model, history = soup_maker.greedy_soup(
                    sds, criterion,
                    points=greedy_points if criterion == regimes.RANKING_CRITERION_PHYSICS else None,
                    compiled=True,
                )

                # Saving (soup, plot, and the raw greedy acceptance history)...
                tag = fnames.sweep_tag(regimes.SOUP_TYPE_GREEDY, criterion, k)
                name = fnames.soup_name(soup_stem, tag)
                model_label = f"{regimes.SOUP_REGIME_SIGNREBASIN}/{regimes.SOUP_TYPE_GREEDY}/{alignment}"
                greedy_artifacts.save_all(
                    problem, model, name, model_label, title=title,
                    greedy_history=(seeds, history),
                )

                _log(regimes.SOUP_TYPE_GREEDY, criterion, k, seeds, name)

    if do_uniform:
        uniform_artifacts.write_done_marker()
    if do_greedy:
        greedy_artifacts.write_done_marker()
