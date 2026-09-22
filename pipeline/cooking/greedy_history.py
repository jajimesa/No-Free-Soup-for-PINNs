import os
import json
import warnings

from utilities.persistence import load_ranking, GreedyHistoryCSV
from utilities.entrypoint import env_str, env_bool, validate_run_params
from configuration import file_names as fnames
from configuration import regimes


#####################################################
TRAINING_REGIME = "independent"
PROBLEM         = "burgers"
ARCH            = "A2"

AGGREGATE_NAIVE    = True
AGGREGATE_ENSEMBLE = True
AGGREGATE_GIT_REBASIN = True
AGGREGATE_SIGN_REBASIN = True
#####################################################

TRAINING_REGIME = env_str("PINN_TRAINING_REGIME", TRAINING_REGIME)
PROBLEM         = env_str("PINN_PROBLEM", PROBLEM)
ARCH            = env_str("PINN_ARCH", ARCH)

AGGREGATE_NAIVE        = env_bool("PINN_AGGREGATE_NAIVE", AGGREGATE_NAIVE)
AGGREGATE_ENSEMBLE     = env_bool("PINN_AGGREGATE_ENSEMBLE", AGGREGATE_ENSEMBLE)
AGGREGATE_GIT_REBASIN  = env_bool("PINN_AGGREGATE_GIT_REBASIN", AGGREGATE_GIT_REBASIN)
AGGREGATE_SIGN_REBASIN = env_bool("PINN_AGGREGATE_SIGN_REBASIN", AGGREGATE_SIGN_REBASIN)

validate_run_params(PROBLEM, ARCH, training_regime=TRAINING_REGIME)


def _log(soup_regime, ranking_criterion, k_sweep, num_accepted, name):
    print(f"[GREEDY_HISTORY] soup_regime={soup_regime} ranking_criterion={ranking_criterion} k={k_sweep} num_accepted={num_accepted} -> {name}")


# Reading back the ranking if already computed...
ranked_rows = load_ranking(TRAINING_REGIME, PROBLEM, ARCH)
if not ranked_rows:
    warnings.warn(
        f"[GREEDY_HISTORY] No ranking for {TRAINING_REGIME}/{PROBLEM}/{ARCH} in outputs/ingredients/ranking.csv; "
        f"run pipeline/selection/ranking.py first. Skipping."
    )
    raise SystemExit(0)
N_ingredients = len(ranked_rows)

greedy_history_csv = GreedyHistoryCSV()


if AGGREGATE_ENSEMBLE:
    greedy_path = fnames.soups_dir(TRAINING_REGIME, PROBLEM, ARCH, regimes.SOUP_REGIME_ENSEMBLE, regimes.SOUP_TYPE_GREEDY)

    criterion = regimes.RANKING_CRITERION_L2  # ensemble is oracle-only: ranked and greedily scored by L2

    rows = []
    for k in range(1, N_ingredients + 1):

        tag = fnames.sweep_tag(regimes.SOUP_TYPE_GREEDY, criterion, k)
        name = fnames.soup_name(fnames.ENSEMBLE_STEM, tag)
        json_path = fnames.greedy_history_json(greedy_path, name)
        if not os.path.isfile(json_path):
            warnings.warn(
                f"[GREEDY_HISTORY] no history JSON at {json_path}; "
                f"run pipeline/cooking/ensemble.py first. Skipping."
            )
            continue

        with open(json_path) as f:
            sweep = json.load(f)

        num_accepted = sum(1 for a in sweep["accepted"] if a)
        rows.append({
            "training_regime": TRAINING_REGIME,
            "soup_regime": regimes.SOUP_REGIME_ENSEMBLE,
            "matching_type": "",
            "problem": PROBLEM,
            "arch": ARCH,
            "ranking_criterion": criterion,
            "k_sweep": k,
            "seeds": fnames.seed_list(sweep["seeds"]),
            "scores": ", ".join(str(s) for s in sweep["scores"]),
            "accepted": ", ".join(str(a) for a in sweep["accepted"]),
            "num_accepted": num_accepted,
        })

        _log(regimes.SOUP_REGIME_ENSEMBLE, criterion, k, num_accepted, name)

    greedy_history_csv.save_all(rows, TRAINING_REGIME, PROBLEM, ARCH, regimes.SOUP_REGIME_ENSEMBLE)


for soup_regime, stem, matching_type, greedy_path, warn_script, run in (
    (regimes.SOUP_REGIME_NAIVE, fnames.NAIVE_SOUP_STEM, "",
     fnames.soups_dir(TRAINING_REGIME, PROBLEM, ARCH, regimes.SOUP_REGIME_NAIVE, regimes.SOUP_TYPE_GREEDY),
     "cooking/naive.py", AGGREGATE_NAIVE),
    (regimes.SOUP_REGIME_GITREBASIN, fnames.GITREBASIN_WM_SOUP_STEM, regimes.WEIGHT_MATCHING,
     fnames.git_rebasin_soups_dir(TRAINING_REGIME, PROBLEM, ARCH, regimes.SOUP_TYPE_GREEDY, regimes.WEIGHT_MATCHING),
     "cooking/git_rebasin.py", AGGREGATE_GIT_REBASIN),
    (regimes.SOUP_REGIME_GITREBASIN, fnames.GITREBASIN_AM_SOUP_STEM, regimes.ACTIVATION_MATCHING,
     fnames.git_rebasin_soups_dir(TRAINING_REGIME, PROBLEM, ARCH, regimes.SOUP_TYPE_GREEDY, regimes.ACTIVATION_MATCHING),
     "cooking/git_rebasin.py", AGGREGATE_GIT_REBASIN),
    (regimes.SOUP_REGIME_SIGNREBASIN, fnames.SIGNREBASIN_WM_SOUP_STEM, regimes.WEIGHT_MATCHING,
     fnames.sign_rebasin_soups_dir(TRAINING_REGIME, PROBLEM, ARCH, regimes.SOUP_TYPE_GREEDY, regimes.WEIGHT_MATCHING),
     "cooking/sign_rebasin.py", AGGREGATE_SIGN_REBASIN),
    (regimes.SOUP_REGIME_SIGNREBASIN, fnames.SIGNREBASIN_AM_SOUP_STEM, regimes.ACTIVATION_MATCHING,
     fnames.sign_rebasin_soups_dir(TRAINING_REGIME, PROBLEM, ARCH, regimes.SOUP_TYPE_GREEDY, regimes.ACTIVATION_MATCHING),
     "cooking/sign_rebasin.py", AGGREGATE_SIGN_REBASIN),
):
    if not run:
        continue

    rows = []
    for criterion in (regimes.RANKING_CRITERION_PHYSICS, regimes.RANKING_CRITERION_L2):
        for k in range(1, N_ingredients + 1):

            tag = fnames.sweep_tag(regimes.SOUP_TYPE_GREEDY, criterion, k)
            name = fnames.soup_name(stem, tag)
            json_path = fnames.greedy_history_json(greedy_path, name)
            if not os.path.isfile(json_path):
                warnings.warn(
                    f"[GREEDY_HISTORY] no history JSON at {json_path}; "
                    f"run {warn_script} first. Skipping."
                )
                continue

            with open(json_path) as f:
                sweep = json.load(f)

            num_accepted = sum(1 for a in sweep["accepted"] if a)
            rows.append({
                "training_regime": TRAINING_REGIME,
                "soup_regime": soup_regime,
                "matching_type": matching_type,
                "problem": PROBLEM,
                "arch": ARCH,
                "ranking_criterion": criterion,
                "k_sweep": k,
                "seeds": fnames.seed_list(sweep["seeds"]),
                "scores": ", ".join(str(s) for s in sweep["scores"]),
                "accepted": ", ".join(str(a) for a in sweep["accepted"]),
                "num_accepted": num_accepted,
            })

            _log(soup_regime, criterion, k, num_accepted, name)

    greedy_history_csv.save_all(rows, TRAINING_REGIME, PROBLEM, ARCH, soup_regime, matching_type=matching_type)

