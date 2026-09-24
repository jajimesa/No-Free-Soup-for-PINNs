import os
import warnings

import numpy as np
import pandas as pd

from configuration import file_names as fnames
from configuration import regimes
from configuration.experiments import SOUP_BY_METHOD, SOUP_BY_METHOD_SUMMARY
from pipeline.experiments.experiment_metrics import log10_error_ratio


# Routes and files definitions...

SOUPS_CSV = fnames.soups_csv(fnames.SOUPS_ROOT)
RANKING_CSV = fnames.ranking_csv(fnames.INGREDIENTS_ROOT)

DATA_CSV = fnames.results_data_csv(SOUP_BY_METHOD)
SUMMARY_CSV = fnames.results_data_csv(SOUP_BY_METHOD_SUMMARY)

POOL_SIZE = 2                      # the uniform two-ingredient soup, where the greedy recipe stops

METHOD_ORDER = (
    (regimes.SOUP_REGIME_NAIVE, ""),
    (regimes.SOUP_REGIME_GITREBASIN, regimes.ACTIVATION_MATCHING),
    (regimes.SOUP_REGIME_GITREBASIN, regimes.WEIGHT_MATCHING),
    (regimes.SOUP_REGIME_SIGNREBASIN, regimes.ACTIVATION_MATCHING),
    (regimes.SOUP_REGIME_SIGNREBASIN, regimes.WEIGHT_MATCHING),
    (regimes.SOUP_REGIME_ENSEMBLE, ""),
)

CONFIGURATION_KEY = ["training_regime", "problem", "arch"]


# Helpers...

def ranking_criterion_of(soup_regime):
    """The physics score is not defined for ensembles, so their pool is ranked by the L2 error."""
    if soup_regime == regimes.SOUP_REGIME_ENSEMBLE:
        return regimes.RANKING_CRITERION_L2
    return regimes.RANKING_CRITERION_PHYSICS


def method_rows(soup_regime, matching_type):
    rows = soups[
        (soups["soup_regime"] == soup_regime)
        & (soups["matching_type"] == matching_type)
        & (soups["soup_type"] == regimes.SOUP_TYPE_UNIFORM)
        & (soups["k_sweep"] == POOL_SIZE)
        & (soups["ranking_criterion"] == ranking_criterion_of(soup_regime))
    ]
    return rows[CONFIGURATION_KEY + ["l2_relative_error"]]


def summary_record(training_regime, soup_regime, matching_type, y):
    return {
        "training_regime": training_regime,
        "soup_regime": soup_regime,
        "matching_type": matching_type,
        "n_configurations": len(y),
        "y_median": float(np.median(y)),
        "y_q1": float(np.percentile(y, 25)),
        "y_q3": float(np.percentile(y, 75)),
        "n_improved": int((y < 0).sum()),
    }


if __name__ == "__main__":

    # Step (1): loading the data
    #   - Every predictor is measured against u_best, the ingredient ranked first by the physics score
    #────────────────────────────────────────────────────────────────────────────────────────────

    soups = pd.read_csv(SOUPS_CSV)
    soups["matching_type"] = soups["matching_type"].fillna("")
    ranking = pd.read_csv(RANKING_CSV)

    best = ranking[ranking["rank_physics"] == 1][CONFIGURATION_KEY + ["l2_relative_error"]]
    best = best.rename(columns={"l2_relative_error": "l2_best"})


    # Step (2): one y per configuration and method
    #────────────────────────────────────────────────────────────────────────────────────────────

    frames = []
    for soup_regime, matching_type in METHOD_ORDER:
        rows = method_rows(soup_regime, matching_type).merge(best, on=CONFIGURATION_KEY, how="inner")
        rows["soup_regime"] = soup_regime
        rows["matching_type"] = matching_type
        rows["y"] = log10_error_ratio(rows["l2_relative_error"], rows["l2_best"])
        frames.append(rows)

    results = pd.concat(frames, ignore_index=True)

    os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
    results.to_csv(DATA_CSV, index=False)


    # Step (3): the aggregates, per training regime and method
    #────────────────────────────────────────────────────────────────────────────────────────────

    n_expected = best.groupby("training_regime").size()

    summary_rows = []
    for training_regime in regimes.TRAINING_REGIME_ORDER:
        for soup_regime, matching_type in METHOD_ORDER:
            y = results[
                (results["training_regime"] == training_regime)
                & (results["soup_regime"] == soup_regime)
                & (results["matching_type"] == matching_type)
            ]["y"].to_numpy()

            if len(y) != n_expected.get(training_regime, 0):
                warnings.warn(
                    f"[SOUP_BY_METHOD] {training_regime}/{soup_regime}/{matching_type or '-'}: "
                    f"{len(y)} configurations, expected {n_expected.get(training_regime, 0)}."
                )
            if len(y) == 0:
                continue

            summary_rows.append(summary_record(training_regime, soup_regime, matching_type, y))

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SUMMARY_CSV, index=False)

    print(f"[SOUP_BY_METHOD] Wrote {DATA_CSV} and {SUMMARY_CSV}")
