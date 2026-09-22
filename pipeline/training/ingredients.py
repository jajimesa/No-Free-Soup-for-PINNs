import os

import warnings

from utilities.persistence import IngredientsCSV, TrainingArtifacts
from utilities.entrypoint import env_str, validate_run_params
from configuration.hyperparameters import LR_BASE, RHO_GRID
from configuration.determinism import N_CHILDREN, MAX_ATTEMPTS, ingredient_seed
from configuration import file_names as fnames


#####################################################
TRAINING_REGIME = "independent"
PROBLEM         = "burgers"
ARCH            = "A2"
#####################################################

TRAINING_REGIME = env_str("PINN_TRAINING_REGIME", TRAINING_REGIME)
PROBLEM         = env_str("PINN_PROBLEM", PROBLEM)
ARCH            = env_str("PINN_ARCH", ARCH)

validate_run_params(PROBLEM, ARCH, training_regime=TRAINING_REGIME)


def _exhausted_rank_key(config):
    """
    Sort key picking the best of an ingredient's exhausted attempts: lowest
    max data-fidelity violation first, then a finished run over a
    non-finite one, then the lowest attempt index.
    """
    violations = [v for k, v in config.items() if k.endswith("_violation") and v is not None]
    max_violation = max(violations) if violations else float("inf")
    finished = config.get("l2_lbfgs") is not None
    return (max_violation, 0 if finished else 1, config["attempt"])


# Rebuilding outputs/ingredients/ingredients.csv from what training left on disk.
# No training, no model loads: every attempt's verdict already lives in its
# config.json, so this only walks the tree the seed formula predicts and picks
# the first accepted attempt of each ingredient -- or, having exhausted every
# attempt without one, the least-bad rejected attempt.
path = fnames.ingredients_dir(TRAINING_REGIME, PROBLEM, ARCH)

rows = []
for ingredient in range(N_CHILDREN):

    rho = RHO_GRID[ingredient]
    lr  = LR_BASE * rho
    ingredient_dir = fnames.lr_dir(path, lr)
    accepted = None
    attempts_seen = []

    for attempt in range(MAX_ATTEMPTS):

        seed = ingredient_seed(TRAINING_REGIME, ingredient, attempt)
        attempt_dir = fnames.seed_dir(ingredient_dir, seed)
        artifacts = TrainingArtifacts(attempt_dir)

        if not artifacts.is_done() or not os.path.isfile(fnames.config_json(attempt_dir)):
            continue

        config = artifacts.load_config()
        attempts_seen.append(config)
        if not config["accepted"]:
            continue

        ckpt_path = fnames.best_lbfgs_ckpt(fnames.ckpt_dir(attempt_dir))
        if not os.path.isfile(ckpt_path):
            warnings.warn(
                f"[INGREDIENTS] ingredient {ingredient}, seed {seed}: accepted but no "
                f"checkpoint at {ckpt_path}; skipping this attempt."
            )
            continue

        accepted = config
        break

    if accepted is not None:
        chosen = accepted
    elif len(attempts_seen) == MAX_ATTEMPTS:
        chosen = min(attempts_seen, key=_exhausted_rank_key)
        warnings.warn(
            f"[INGREDIENTS] ingredient {ingredient}: exhausted {MAX_ATTEMPTS} attempts without "
            f"acceptance; recording attempt {chosen['attempt']} (lowest violation)."
        )
    else:
        warnings.warn(
            f"[INGREDIENTS] ingredient {ingredient}: no accepted attempt on disk yet; it will "
            f"be missing from ingredients.csv."
        )
        continue

    rows.append({
        "training_regime": TRAINING_REGIME, "problem": PROBLEM, "arch": ARCH,
        "ingredient": ingredient, "attempt": chosen["attempt"],
        "rho": chosen["rho"], "lr": chosen["lr"], "seed": chosen["seed"],
        "l2_adam": chosen["l2_adam"] if chosen["l2_adam"] is not None else "",
        "l2_lbfgs": chosen["l2_lbfgs"] if chosen["l2_lbfgs"] is not None else "",
        "ic_violation": chosen.get("ic_violation") if chosen.get("ic_violation") is not None else "",
        "bc_violation": chosen.get("bc_violation") if chosen.get("bc_violation") is not None else "",
    })

IngredientsCSV().save_all(rows, TRAINING_REGIME, PROBLEM, ARCH)

print(f"[INGREDIENTS] {TRAINING_REGIME}/{PROBLEM}/{ARCH} -> {len(rows)}/{N_CHILDREN} ingredients:")
for row in rows:
    l2_lbfgs = f"{row['l2_lbfgs']:.4e}" if row["l2_lbfgs"] != "" else "n/a"
    print(f"  ingredient {row['ingredient']}: seed {row['seed']} (attempt {row['attempt']}), "
          f"lr={row['lr']:.3e}, l2_lbfgs={l2_lbfgs}")
