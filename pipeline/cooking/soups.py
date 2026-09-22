import os
os.environ["DDE_BACKEND"] = "pytorch"

import warnings

import libraries.deepxde as dde

from equations.cauchy_problem import CauchyProblemHC
from utilities.soup_maker import SoupMaker
from utilities.evaluation import physics_score, l2_relative_error
from utilities.grids import build_grid
from utilities.persistence import (
    find_checkpoints, load_state_dicts, load_state_dict, load_grid, load_ranking,
    load_greedy_history, build_model, load_ingredients, resolve_ingredient, GridCache, SoupCSV
)
from utilities.entrypoint import env_str, env_bool, validate_run_params
from configuration import file_names as fnames
from configuration import regimes
from configuration.architectures import ARCHITECTURES, PROBLEMS
from configuration.hyperparameters import (
    ACTIVATION, INITIALISER,
    NUM_PDE_TRAINING, NUM_BC_TRAINING, NUM_IC_TRAINING, NUM_TEST, SAMPLING_DISTRIBUTION,
)
from configuration.determinism import GLOBAL_RNG_SEED

dde.config.set_random_seed(GLOBAL_RNG_SEED)


#####################################################
TRAINING_REGIME = "independent"
PROBLEM         = "burgers"
ARCH            = "A2"

AGGREGATE_ENSEMBLE = True
AGGREGATE_NAIVE    = True
AGGREGATE_UNIFORM_GIT_REBASIN = True
AGGREGATE_GREEDY_GIT_REBASIN  = True
AGGREGATE_UNIFORM_SIGN_REBASIN = True
AGGREGATE_GREEDY_SIGN_REBASIN  = True

AGGREGATE_UNIFORM = True
AGGREGATE_GREEDY  = True
#####################################################

TRAINING_REGIME = env_str("PINN_TRAINING_REGIME", TRAINING_REGIME)
PROBLEM         = env_str("PINN_PROBLEM", PROBLEM)
ARCH            = env_str("PINN_ARCH", ARCH)

AGGREGATE_ENSEMBLE = env_bool("PINN_AGGREGATE_ENSEMBLE", AGGREGATE_ENSEMBLE)
AGGREGATE_NAIVE    = env_bool("PINN_AGGREGATE_NAIVE", AGGREGATE_NAIVE)
AGGREGATE_UNIFORM_GIT_REBASIN  = env_bool("PINN_AGGREGATE_UNIFORM_GIT_REBASIN", AGGREGATE_UNIFORM_GIT_REBASIN)
AGGREGATE_GREEDY_GIT_REBASIN   = env_bool("PINN_AGGREGATE_GREEDY_GIT_REBASIN", AGGREGATE_GREEDY_GIT_REBASIN)
AGGREGATE_UNIFORM_SIGN_REBASIN = env_bool("PINN_AGGREGATE_UNIFORM_SIGN_REBASIN", AGGREGATE_UNIFORM_SIGN_REBASIN)
AGGREGATE_GREEDY_SIGN_REBASIN  = env_bool("PINN_AGGREGATE_GREEDY_SIGN_REBASIN", AGGREGATE_GREEDY_SIGN_REBASIN)

AGGREGATE_UNIFORM = env_bool("PINN_AGGREGATE_UNIFORM", AGGREGATE_UNIFORM)
AGGREGATE_GREEDY  = env_bool("PINN_AGGREGATE_GREEDY", AGGREGATE_GREEDY)

validate_run_params(PROBLEM, ARCH, training_regime=TRAINING_REGIME)


def _log(soup_regime, soup_type, ranking_criterion, k_sweep, seeds, name):
    print(f"[SOUPS] soup_regime={soup_regime} soup_type={soup_type} ranking_criterion={ranking_criterion} k_sweep={k_sweep} seeds={seeds} -> {name}")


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

# Reading back the ranking already computed by pipeline/selection/ranking.py...
ranked_rows = load_ranking(TRAINING_REGIME, PROBLEM, ARCH)
if not ranked_rows:
    warnings.warn(
        f"[SOUPS] No ranking for {TRAINING_REGIME}/{PROBLEM}/{ARCH} in outputs/ingredients/ranking.csv; "
        f"run pipeline/selection/ranking.py first. Skipping."
    )
    raise SystemExit(0)

by_physics = sorted(ranked_rows, key=lambda row: row["rank_physics"])
by_l2 = sorted(ranked_rows, key=lambda row: row["rank_l2"])
N_ingredients = len(ranked_rows)

# Seeds are metadata now; directories are addressed by ingredient index...
seed_to_ingredient = {row["seed"]: row["ingredient"] for row in load_ingredients(TRAINING_REGIME, PROBLEM, ARCH)}

# Building the tasting grid (X_tasting), held out from certification, to score the soups...
tasting_grid_path = fnames.grid_npz(fnames.TASTING_GRIDS_ROOT, PROBLEM)
if not os.path.isfile(tasting_grid_path):
    X_tasting = build_grid(problem, fnames.TASTING_GRID)
    GridCache(fnames.TASTING_GRIDS_ROOT).save_grid(problem, **X_tasting)
else:
    X_tasting = load_grid(tasting_grid_path)
points = (X_tasting["X_pde"], X_tasting["X_bc"], X_tasting["X_ic"], X_tasting["u_ic"])

# Building the ref grid (X_ref), to calculate the L2 relative error...
X_ref, u_ref = problem.ref_data()

soup_csv = SoupCSV()


if AGGREGATE_ENSEMBLE:
    soup_maker = SoupMaker(
        problem=problem,
        layer_sizes=architecture,
        activation=ACTIVATION,
        initialiser=INITIALISER,
    )

    if AGGREGATE_UNIFORM:
        criterion = regimes.RANKING_CRITERION_L2
        rows = []
        for k in range(1, N_ingredients + 1):

            # Selecting the ingredients from the ranking...
            seeds = [row["seed"] for row in by_l2[:k]]

            model_paths = [
                resolve_ingredient(TRAINING_REGIME, PROBLEM, ARCH, seed_to_ingredient[s])["ckpt_path"]
                for s in seeds
            ]
            checkpoints = find_checkpoints(model_paths)
            state_dicts = load_state_dicts(checkpoints)
            ensemble_model = soup_maker.uniform_ensemble(state_dicts)

            # Scoring it...
            l2_error = l2_relative_error(u_ref, ensemble_model.predict(X_ref))

            rows.append({
                "training_regime": TRAINING_REGIME,
                "soup_regime": regimes.SOUP_REGIME_ENSEMBLE,
                "soup_type": regimes.SOUP_TYPE_UNIFORM,
                "matching_type": "",
                "problem": PROBLEM,
                "arch": ARCH,
                "ranking_criterion": criterion,
                "k_sweep": k,
                "seeds": fnames.seed_list(seeds),
                "physics_score": "",
                "l_pde": "",
                "l_bc": "",
                "l_ic": "",
                "l2_relative_error": l2_error,
            })

            name = fnames.soup_name(fnames.ENSEMBLE_STEM, fnames.sweep_tag(regimes.SOUP_TYPE_UNIFORM, criterion, k))
            _log(regimes.SOUP_REGIME_ENSEMBLE, regimes.SOUP_TYPE_UNIFORM, criterion, k, seeds, name)

        soup_csv.save_all(rows, TRAINING_REGIME, PROBLEM, ARCH, regimes.SOUP_REGIME_ENSEMBLE, regimes.SOUP_TYPE_UNIFORM)

    if AGGREGATE_GREEDY:
        criterion = regimes.RANKING_CRITERION_L2
        rows = []
        for k in range(1, N_ingredients + 1):

            # Selecting the ingredients from the ranking...
            seeds = [row["seed"] for row in by_l2[:k]]

            model_paths = [
                resolve_ingredient(TRAINING_REGIME, PROBLEM, ARCH, seed_to_ingredient[s])["ckpt_path"]
                for s in seeds
            ]
            checkpoints = find_checkpoints(model_paths)
            state_dicts = load_state_dicts(checkpoints)
            ensemble_model, history = soup_maker.greedy_ensemble(state_dicts)
            accepted_seeds = [s for s, entry in zip(seeds, history) if entry["accepted"]]

            # Scoring it...
            l2_error = l2_relative_error(u_ref, ensemble_model.predict(X_ref))

            rows.append({
                "training_regime": TRAINING_REGIME,
                "soup_regime": regimes.SOUP_REGIME_ENSEMBLE,
                "soup_type": regimes.SOUP_TYPE_GREEDY,
                "matching_type": "",
                "problem": PROBLEM,
                "arch": ARCH,
                "ranking_criterion": criterion,
                "k_sweep": k,
                "seeds": fnames.seed_list(accepted_seeds),
                "physics_score": "",
                "l_pde": "",
                "l_bc": "",
                "l_ic": "",
                "l2_relative_error": l2_error,
            })

            name = fnames.soup_name(fnames.ENSEMBLE_STEM, fnames.sweep_tag(regimes.SOUP_TYPE_GREEDY, criterion, k))
            _log(regimes.SOUP_REGIME_ENSEMBLE, regimes.SOUP_TYPE_GREEDY, criterion, k, accepted_seeds, name)

        soup_csv.save_all(rows, TRAINING_REGIME, PROBLEM, ARCH, regimes.SOUP_REGIME_ENSEMBLE, regimes.SOUP_TYPE_GREEDY)


for soup_regime, stem, matching_type, dir_fn, warn_script, run_uniform, run_greedy in (
    (regimes.SOUP_REGIME_NAIVE, fnames.NAIVE_SOUP_STEM, "",
     lambda st: fnames.soups_dir(TRAINING_REGIME, PROBLEM, ARCH, regimes.SOUP_REGIME_NAIVE, st),
     "cooking/naive.py", AGGREGATE_NAIVE and AGGREGATE_UNIFORM, AGGREGATE_NAIVE and AGGREGATE_GREEDY),
    (regimes.SOUP_REGIME_GITREBASIN, fnames.GITREBASIN_WM_SOUP_STEM, regimes.WEIGHT_MATCHING,
     lambda st: fnames.git_rebasin_soups_dir(TRAINING_REGIME, PROBLEM, ARCH, st, regimes.WEIGHT_MATCHING),
     "cooking/git_rebasin.py", AGGREGATE_UNIFORM_GIT_REBASIN, AGGREGATE_GREEDY_GIT_REBASIN),
    (regimes.SOUP_REGIME_GITREBASIN, fnames.GITREBASIN_AM_SOUP_STEM, regimes.ACTIVATION_MATCHING,
     lambda st: fnames.git_rebasin_soups_dir(TRAINING_REGIME, PROBLEM, ARCH, st, regimes.ACTIVATION_MATCHING),
     "cooking/git_rebasin.py", AGGREGATE_UNIFORM_GIT_REBASIN, AGGREGATE_GREEDY_GIT_REBASIN),
    (regimes.SOUP_REGIME_SIGNREBASIN, fnames.SIGNREBASIN_WM_SOUP_STEM, regimes.WEIGHT_MATCHING,
     lambda st: fnames.sign_rebasin_soups_dir(TRAINING_REGIME, PROBLEM, ARCH, st, regimes.WEIGHT_MATCHING),
     "cooking/sign_rebasin.py", AGGREGATE_UNIFORM_SIGN_REBASIN, AGGREGATE_GREEDY_SIGN_REBASIN),
    (regimes.SOUP_REGIME_SIGNREBASIN, fnames.SIGNREBASIN_AM_SOUP_STEM, regimes.ACTIVATION_MATCHING,
     lambda st: fnames.sign_rebasin_soups_dir(TRAINING_REGIME, PROBLEM, ARCH, st, regimes.ACTIVATION_MATCHING),
     "cooking/sign_rebasin.py", AGGREGATE_UNIFORM_SIGN_REBASIN, AGGREGATE_GREEDY_SIGN_REBASIN),
):
    if run_uniform:
        uniform_soups_path = dir_fn(regimes.SOUP_TYPE_UNIFORM)

        rows = []
        for criterion, ranking in (
            (regimes.RANKING_CRITERION_PHYSICS, by_physics),
            (regimes.RANKING_CRITERION_L2, by_l2),
        ):
            for k in range(1, N_ingredients + 1):

                # Selecting the ingredients from the ranking...
                seeds = [row["seed"] for row in ranking[:k]]

                tag = fnames.sweep_tag(regimes.SOUP_TYPE_UNIFORM, criterion, k)
                name = fnames.soup_name(stem, tag)
                ckpt_path = fnames.soup_ckpt(uniform_soups_path, name)
                if not os.path.isfile(ckpt_path):
                    warnings.warn(
                        f"[SOUPS] no soup checkpoint at {ckpt_path}; "
                        f"run {warn_script} first. Skipping."
                    )
                    continue

                state_dict = load_state_dict(ckpt_path)
                model = build_model(problem, architecture, ACTIVATION, INITIALISER, state_dict, compiled=True)

                # Scoring it...
                scores = physics_score(problem, model, points)
                l2_error = l2_relative_error(u_ref, model.predict(X_ref))

                rows.append({
                    "training_regime": TRAINING_REGIME,
                    "soup_regime": soup_regime,
                    "soup_type": regimes.SOUP_TYPE_UNIFORM,
                    "matching_type": matching_type,
                    "problem": PROBLEM,
                    "arch": ARCH,
                    "ranking_criterion": criterion,
                    "k_sweep": k,
                    "seeds": fnames.seed_list(seeds),
                    "physics_score": scores["physics_score"],
                    "l_pde": scores["l_pde"],
                    "l_bc": scores["l_bc"] if scores["l_bc"] is not None else "",
                    "l_ic": scores["l_ic"] if scores["l_ic"] is not None else "",
                    "l2_relative_error": l2_error,
                })

                _log(soup_regime, regimes.SOUP_TYPE_UNIFORM, criterion, k, seeds, name)

        soup_csv.save_all(
            rows, TRAINING_REGIME, PROBLEM, ARCH, soup_regime, regimes.SOUP_TYPE_UNIFORM, matching_type=matching_type,
        )

    if run_greedy:
        greedy_soups_path = dir_fn(regimes.SOUP_TYPE_GREEDY)
        greedy_history = load_greedy_history(TRAINING_REGIME, PROBLEM, ARCH, soup_regime, matching_type)

        rows = []
        for criterion, ranking in (
            (regimes.RANKING_CRITERION_PHYSICS, by_physics),
            (regimes.RANKING_CRITERION_L2, by_l2),
        ):
            for k in range(1, N_ingredients + 1):

                tag = fnames.sweep_tag(regimes.SOUP_TYPE_GREEDY, criterion, k)
                name = fnames.soup_name(stem, tag)
                ckpt_path = fnames.soup_ckpt(greedy_soups_path, name)
                if not os.path.isfile(ckpt_path):
                    warnings.warn(
                        f"[SOUPS] no soup checkpoint at {ckpt_path}; "
                        f"run {warn_script} first. Skipping."
                    )
                    continue

                sweep = next(
                    (r for r in greedy_history if r["ranking_criterion"] == criterion and r["k_sweep"] == k), None,
                )
                if sweep is None:
                    warnings.warn(
                        f"[SOUPS] no greedy_history.csv row for ranking_criterion={criterion} k_sweep={k} "
                        f"soup_regime={soup_regime} matching_type={matching_type}; "
                        f"run {warn_script} first. Skipping."
                    )
                    continue
                accepted_seeds = [s for s, a in zip(sweep["seeds"], sweep["accepted"]) if a]

                state_dict = load_state_dict(ckpt_path)
                model = build_model(problem, architecture, ACTIVATION, INITIALISER, state_dict, compiled=True)

                # Scoring it...
                scores = physics_score(problem, model, points)
                l2_error = l2_relative_error(u_ref, model.predict(X_ref))

                rows.append({
                    "training_regime": TRAINING_REGIME,
                    "soup_regime": soup_regime,
                    "soup_type": regimes.SOUP_TYPE_GREEDY,
                    "matching_type": matching_type,
                    "problem": PROBLEM,
                    "arch": ARCH,
                    "ranking_criterion": criterion,
                    "k_sweep": k,
                    "seeds": fnames.seed_list(accepted_seeds),
                    "physics_score": scores["physics_score"],
                    "l_pde": scores["l_pde"],
                    "l_bc": scores["l_bc"] if scores["l_bc"] is not None else "",
                    "l_ic": scores["l_ic"] if scores["l_ic"] is not None else "",
                    "l2_relative_error": l2_error,
                })

                _log(soup_regime, regimes.SOUP_TYPE_GREEDY, criterion, k, accepted_seeds, name)

        soup_csv.save_all(
            rows, TRAINING_REGIME, PROBLEM, ARCH, soup_regime, regimes.SOUP_TYPE_GREEDY, matching_type=matching_type,
        )
