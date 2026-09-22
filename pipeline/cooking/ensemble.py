import os
os.environ["DDE_BACKEND"] = "pytorch"

import warnings

import matplotlib
matplotlib.use("Agg")
import libraries.deepxde as dde

from equations.cauchy_problem import CauchyProblemHC
from utilities.soup_maker import SoupMaker
from utilities.persistence import (
    find_checkpoints, load_state_dicts, load_ranking, load_ingredients, resolve_ingredient, AveragingArtifacts,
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
from configuration.determinism import GLOBAL_RNG_SEED

dde.config.set_random_seed(GLOBAL_RNG_SEED)


#####################################################
TRAINING_REGIME = "independent"
PROBLEM         = "burgers"
ARCH            = "A2"

RUN_UNIFORM = True
RUN_GREEDY  = True
#####################################################

TRAINING_REGIME = env_str("PINN_TRAINING_REGIME", TRAINING_REGIME)
PROBLEM         = env_str("PINN_PROBLEM", PROBLEM)
ARCH            = env_str("PINN_ARCH", ARCH)

validate_run_params(PROBLEM, ARCH, training_regime=TRAINING_REGIME)


def _log(soup_type, ranking_criterion, k_sweep, seeds, name):
    print(f"[ENSEMBLE] soup_type={soup_type} ranking_criterion={ranking_criterion} k_sweep={k_sweep} seeds={seeds} -> {name}")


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
        f"[ENSEMBLE] No ranking for {TRAINING_REGIME}/{PROBLEM}/{ARCH} in outputs/ingredients/ranking.csv; "
        f"run pipeline/selection/ranking.py first. Skipping."
    )
    raise SystemExit(0)

by_l2 = sorted(ranked_rows, key=lambda row: row["rank_l2"])
N_ingredients = len(ranked_rows)

# Seeds are metadata now; directories are addressed by ingredient index...
seed_to_ingredient = {row["seed"]: row["ingredient"] for row in load_ingredients(TRAINING_REGIME, PROBLEM, ARCH)}

# Creating the soup factory...
soup_maker = SoupMaker(
    problem=problem,
    layer_sizes=architecture,
    activation=ACTIVATION,
    initialiser=INITIALISER,
)

title = build_plot_title(TRAINING_REGIME, PROBLEM, ARCH)

#────────────────────────────────────────────────────────────────────────────────────────
# Uniform ensemble (w_i = 1/k)
#   - Swept over k = 1,...,N candidates
#   - **Sorted by `l2_relative_error`** (ensemble is an oracle)
# -------------------------------------------------------------
# *Recipe*:
#   *Input*: Set {C_1, ..., C_k} of ingredients, **not necessarily sorted in any way**.
#   return average(output(ingredients))
#────────────────────────────────────────────────────────────────────────────────────────
if RUN_UNIFORM:
    soups_path = fnames.soups_dir(TRAINING_REGIME, PROBLEM, ARCH, regimes.SOUP_REGIME_ENSEMBLE, regimes.SOUP_TYPE_UNIFORM)
    averaging_artifacts = AveragingArtifacts(soups_path)

if RUN_UNIFORM and not averaging_artifacts.is_done():
    criterion = regimes.RANKING_CRITERION_L2
    for k in range(1, N_ingredients + 1):

        # Selecting the ingredients from the ranking...
        seeds = [row["seed"] for row in by_l2[:k]]

        model_paths = [
            resolve_ingredient(TRAINING_REGIME, PROBLEM, ARCH, seed_to_ingredient[s])["ckpt_path"]
            for s in seeds
        ]
        checkpoints = find_checkpoints(model_paths)
        state_dicts = load_state_dicts(checkpoints)

        # Creating the ensemble...
        ensemble_model = soup_maker.uniform_ensemble(state_dicts)

        # Saving...
        tag = fnames.sweep_tag(regimes.SOUP_TYPE_UNIFORM, criterion, k)
        name = fnames.soup_name(fnames.ENSEMBLE_STEM, tag)
        model_label = f"{regimes.SOUP_REGIME_ENSEMBLE}/{regimes.SOUP_TYPE_UNIFORM}"
        averaging_artifacts.save_all(problem, ensemble_model, name, model_label, save_weights=False, title=title)

        _log(regimes.SOUP_TYPE_UNIFORM, criterion, k, seeds, name)

    averaging_artifacts.write_done_marker()
elif RUN_UNIFORM:
    print(f"[ENSEMBLE] uniform: already computed, skipping.")


#────────────────────────────────────────────────────────────────────────────────────────────────────────
# Greedy ensemble
#   - Swept over k = 1,...,N candidates
#   - Sorted by L2 relative error
#   - Ingredients added iif do not worsen the soup
# -------------------------------------------------------------
# *Recipe*:
#   *Input*: Potential {C_1, ..., C_k} ingredients sorted in decreasing order of `l2_relative_error`
#   ingredients <- {}
#   for i=1 to k do
#       if `l2_relative_error`(average(output(ingredients ∪ {C_i}))) >= 
#          `l2_relative_error`(average(output(ingredients))) then
#           ingredients <- ingredients ∪ {C_i}
#   return average(output(ingredients))
#────────────────────────────────────────────────────────────────────────────────────────────────────────
if RUN_GREEDY:
    soups_path = fnames.soups_dir(TRAINING_REGIME, PROBLEM, ARCH, regimes.SOUP_REGIME_ENSEMBLE, regimes.SOUP_TYPE_GREEDY)
    averaging_artifacts = AveragingArtifacts(soups_path)

if RUN_GREEDY and not averaging_artifacts.is_done():
    criterion = regimes.RANKING_CRITERION_L2
    for k in range(1, N_ingredients + 1):

        # Selecting the ingredients from the ranking...
        seeds = [row["seed"] for row in by_l2[:k]]

        model_paths = [
            resolve_ingredient(TRAINING_REGIME, PROBLEM, ARCH, seed_to_ingredient[s])["ckpt_path"]
            for s in seeds
        ]
        checkpoints = find_checkpoints(model_paths)
        state_dicts = load_state_dicts(checkpoints)

        # Creating the ensemble...
        ensemble_model, history = soup_maker.greedy_ensemble(state_dicts)

        # Saving...
        tag = fnames.sweep_tag(regimes.SOUP_TYPE_GREEDY, criterion, k)
        name = fnames.soup_name(fnames.ENSEMBLE_STEM, tag)
        model_label = f"{regimes.SOUP_REGIME_ENSEMBLE}/{regimes.SOUP_TYPE_GREEDY}"
        averaging_artifacts.save_all(
            problem, ensemble_model, name, model_label, save_weights=False, title=title,
            greedy_history=(seeds, history),
        )

        _log(regimes.SOUP_TYPE_GREEDY, criterion, k, seeds, name)

    averaging_artifacts.write_done_marker()
elif RUN_GREEDY:
    print(f"[ENSEMBLE] greedy: already computed, skipping.")
