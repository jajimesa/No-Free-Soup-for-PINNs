import os
os.environ["DDE_BACKEND"] = "pytorch"

import warnings

import torch
from scipy.stats import kendalltau
import libraries.deepxde as dde

from equations.cauchy_problem import CauchyProblemHC
from utilities.evaluation import physics_score, l2_relative_error
from utilities.grids import build_grid
from utilities.persistence import (
    find_checkpoints, load_state_dicts, load_grid, build_model,
    resolve_ingredient, GridCache, RankingCSV
)
from utilities.entrypoint import env_str, validate_run_params
from configuration import file_names as fnames
from configuration.architectures import ARCHITECTURES, PROBLEMS
from configuration.hyperparameters import (
    ACTIVATION, INITIALISER,
    NUM_PDE_TRAINING, NUM_BC_TRAINING, NUM_IC_TRAINING, NUM_TEST, SAMPLING_DISTRIBUTION,
)
from configuration.determinism import GLOBAL_RNG_SEED, N_CHILDREN

dde.config.set_random_seed(GLOBAL_RNG_SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[RANK] Using device: {DEVICE}")


#####################################################
TRAINING_REGIME = "independent"
PROBLEM         = "burgers"
ARCH            = "A2"
#####################################################

TRAINING_REGIME = env_str("PINN_TRAINING_REGIME", TRAINING_REGIME)
PROBLEM         = env_str("PINN_PROBLEM", PROBLEM)
ARCH            = env_str("PINN_ARCH", ARCH)

validate_run_params(PROBLEM, ARCH, training_regime=TRAINING_REGIME)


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

# Building the ranking grid (X_ranking)
ranking_grid_path = fnames.grid_npz(fnames.RANKING_GRIDS_ROOT, PROBLEM)
if not os.path.isfile(ranking_grid_path):
    X_ranking = build_grid(problem, fnames.RANKING_GRID)
    GridCache(fnames.RANKING_GRIDS_ROOT).save_grid(problem, **X_ranking)
else:
    X_ranking = load_grid(ranking_grid_path)

# Ranking always spans every ingredient the project defines for each regime...
SEEDS = []
model_paths = []
for ingredient in range(N_CHILDREN):
    try:
        row = resolve_ingredient(TRAINING_REGIME, PROBLEM, ARCH, ingredient)
    except KeyError:
        warnings.warn(f"[RANK] ingredient {ingredient}: no promoted ingredient yet; skipping.")
        continue
    if not os.path.exists(row["ckpt_path"]):
        warnings.warn(f"[RANK] seed {row['seed']}: no checkpoint at {row['ckpt_path']}; skipping.")
        continue
    SEEDS.append(row["seed"])
    model_paths.append(row["ckpt_path"])

# Score every seed, individually, under physics score and L2 relative error criteria...
points = (X_ranking["X_pde"], X_ranking["X_bc"], X_ranking["X_ic"], X_ranking["u_ic"])

X_ref, u_ref = problem.ref_data()

checkpoints = find_checkpoints(model_paths)
state_dicts = load_state_dicts(checkpoints)

rows = []
for seed, state_dict in zip(SEEDS, state_dicts):
    model = build_model(problem, architecture, ACTIVATION, INITIALISER, state_dict, compiled=True)

    scores = physics_score(problem, model, points)
    l2_error = l2_relative_error(u_ref, model.predict(X_ref))

    rows.append({
        "training_regime": TRAINING_REGIME,
        "problem": PROBLEM,
        "arch": ARCH,
        "seed": seed,
        "physics_score": scores["physics_score"],
        "l_pde": scores["l_pde"],
        "l_bc": scores["l_bc"] if scores["l_bc"] is not None else "",
        "l_ic": scores["l_ic"] if scores["l_ic"] is not None else "",
        "l2_relative_error": l2_error,
    })

# Ranking (acts by reference)...
by_physics = sorted(rows, key=lambda row: row["physics_score"])
rank = 1
for row in by_physics:
    row["rank_physics"] = rank
    rank += 1

by_l2 = sorted(rows, key=lambda row: row["l2_relative_error"])
rank = 1
for row in by_l2:
    row["rank_l2"] = rank
    rank += 1

print(f"[RANK] {TRAINING_REGIME}/{PROBLEM}/{ARCH} -> {len(rows)} seeds ranked:")
for row in by_physics:
    print(
        f"  seed {row['seed']}: "
        f"#{row['rank_physics']} score={row['physics_score']:.3e}  "
        f"#{row['rank_l2']} l2={row['l2_relative_error']:.3e}"
    )

# Is there agreement between the method selection and the oracle?
physics_ranks = [row["rank_physics"] for row in rows]
l2_ranks = [row["rank_l2"] for row in rows]
tau, p_value = kendalltau(physics_ranks, l2_ranks)
for row in rows:
    row["kendall_tau"] = tau
    row["kendall_p_value"] = p_value

tau_meaning = (
    "+1 = score agrees with oracle; "
    "-1 = they're inverted; 0 = no relationship"
)
print(f"[RANK] Kendall tau(physics, oracle) = {tau:.3f} (p={p_value:.3f}) [{tau_meaning}]")

# Saving...
RankingCSV().save_all(rows, TRAINING_REGIME, PROBLEM, ARCH)
