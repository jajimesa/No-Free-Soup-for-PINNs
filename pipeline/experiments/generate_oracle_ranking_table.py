import os

import numpy as np
import pandas as pd

from configuration import file_names as fnames
from configuration import regimes
from configuration.experiments import ORACLE_RANKING
from pipeline.experiments.experiment_metrics import log10_error_ratio


# Routes and files definitions...

SOUPS_CSV = fnames.soups_csv(fnames.SOUPS_ROOT)
RANKING_CSV = fnames.ranking_csv(fnames.INGREDIENTS_ROOT)
GREEDY_HISTORY_CSV = fnames.greedy_history_csv(fnames.SOUPS_ROOT)

DATA_CSV = fnames.results_data_csv(ORACLE_RANKING)
OUTPUT_TEX = fnames.results_table_tex(ORACLE_RANKING)

CONFIG_KEY = ["training_regime", "problem", "arch"]

# Main-text verdicts recomputed with the oracle (relative L2 error) in place of the physics score,
# both to rank each pool and in the greedy acceptance test. Each criterion is measured against its
# own reference ingredient: top-ranked by the score, or best in pool by the oracle.
CRITERION_ROWS = (
    (regimes.RANKING_CRITERION_PHYSICS, "score"),
    (regimes.RANKING_CRITERION_L2, "oracle"),
)

# Row groups, as in the score-fidelity table: every configuration, then one training regime at a time.
SUBSET_ALL = "all"
SUBSET_LABELS = {
    SUBSET_ALL: "All",
    regimes.TRAINING_REGIME_INDEPENDENT: "\\texttt{independent}",
    regimes.TRAINING_REGIME_EARLY: "\\texttt{early}",
    regimes.TRAINING_REGIME_LATE: "\\texttt{late}",
}

# The greedy run is recorded at every k_sweep; the full run is the one handed all eight ingredients.
GREEDY_FULL_RUN_K = 8


# Helpers...

def reference_errors(ranking, criterion):
    """Relative L2 error of each configuration's reference ingredient under `criterion`."""
    if criterion == regimes.RANKING_CRITERION_PHYSICS:
        return ranking[ranking["rank_physics"] == 1].set_index(CONFIG_KEY)["l2_relative_error"]
    return ranking.groupby(CONFIG_KEY)["l2_relative_error"].min()


def best_soups(soups, criterion):
    """Best soup per configuration over the averaging methods, both recipes and every k <= 8."""
    candidates = soups[
        (soups["soup_regime"] != regimes.SOUP_REGIME_ENSEMBLE)
        & (soups["ranking_criterion"] == criterion)
    ]
    return candidates.loc[candidates.groupby(CONFIG_KEY)["l2_relative_error"].idxmin()].set_index(CONFIG_KEY)


def full_greedy_runs(greedy_history, criterion):
    return greedy_history[
        (greedy_history["soup_regime"] != regimes.SOUP_REGIME_ENSEMBLE)
        & (greedy_history["ranking_criterion"] == criterion)
        & (greedy_history["k_sweep"] == GREEDY_FULL_RUN_K)
    ]


def format_signed(value):
    """Rounds before signing, so a -0.0004 prints as 0.000 and not as -0.000."""
    value = round(float(value), 3) + 0.0
    return f"${value:.3f}$"


def summarise(soups, ranking, greedy_history, criterion):
    reference = reference_errors(ranking, criterion)
    best = best_soups(soups, criterion)
    y = pd.Series(
        [log10_error_ratio(l2, reference.loc[key]) for key, l2 in best["l2_relative_error"].items()],
        index=best.index,
    )
    runs = full_greedy_runs(greedy_history, criterion)
    return {
        "criterion": criterion,
        "n_configurations": len(y),
        "n_improved": int((y < 0).sum()),
        "y_median": float(np.median(y)),
        "y_mean": float(np.mean(y)),
        "n_best_greedy": int((best["soup_type"] == regimes.SOUP_TYPE_GREEDY).sum()),
        "n_greedy_runs": len(runs),
        "n_runs_keep_2": int((runs["num_accepted"] >= 2).sum()),
        "n_runs_keep_3": int((runs["num_accepted"] >= 3).sum()),
        "max_accepted": int(runs["num_accepted"].max()),
    }


# Data...

soups = pd.read_csv(SOUPS_CSV)
ranking = pd.read_csv(RANKING_CSV)
greedy_history = pd.read_csv(GREEDY_HISTORY_CSV)


def subset(frame, name):
    return frame if name == SUBSET_ALL else frame[frame["training_regime"] == name]


summaries = []
for subset_name in (SUBSET_ALL,) + tuple(regimes.TRAINING_REGIME_ORDER):
    for criterion, _ in CRITERION_ROWS:
        summary = summarise(
            subset(soups, subset_name), subset(ranking, subset_name), subset(greedy_history, subset_name), criterion,
        )
        summaries.append({"subset": subset_name, **summary})

os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
pd.DataFrame(summaries).to_csv(DATA_CSV, index=False)


# Table...

CRITERION_LABELS = dict(CRITERION_ROWS)


def table_row(s, first_in_subset):
    label = SUBSET_LABELS[s["subset"]] if first_in_subset else ""
    n_cfg, n_runs = s["n_configurations"], s["n_greedy_runs"]
    cells = [
        label,
        CRITERION_LABELS[s["criterion"]],
        f"{s['n_improved']}/{n_cfg}",
        format_signed(s["y_mean"]),
        f"{s['n_best_greedy']}/{n_cfg}",
        f"{s['n_runs_keep_2']}/{n_runs}",
        f"{s['n_runs_keep_3']}/{n_runs}",
        f"{s['max_accepted']}",
    ]
    return " & ".join(cells) + " \\\\"


lines = []
lines.append("\\begin{table}")
lines.append("\\centering")
lines.append("\\footnotesize")
lines.append("\\begin{tabular}{llcccccc}")
lines.append("\\toprule")
lines.append(" & & \\multicolumn{3}{c}{Best soup} & \\multicolumn{3}{c}{Greedy runs} \\\\")
lines.append("\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}")
lines.append("Subset & Ranking & $y<0$ & Mean $y$ & Greedy & $k\\geq2$ & $k\\geq3$ & Max.\\ $k$ \\\\")
lines.append("\\midrule")

previous_subset = None
for s in summaries:
    if s["subset"] != previous_subset and previous_subset == SUBSET_ALL:
        lines.append("\\midrule")
        lines.append("\\multicolumn{8}{l}{\\emph{By tr. regime}} \\\\")
    lines.append(table_row(s, s["subset"] != previous_subset))
    previous_subset = s["subset"]

lines.append("\\bottomrule")
lines.append("\\end{tabular}")
lines.append("\\label{tab:oracle_ranking}")
lines.append("\\end{table}")

os.makedirs(os.path.dirname(OUTPUT_TEX), exist_ok=True)
with open(OUTPUT_TEX, "w", encoding="utf-8") as tex_file:
    for line in lines:
        tex_file.write(line + "\n")

for s in summaries:
    print(f"[TABLE] {s['subset']:<12} {s['criterion']:<6} improved {s['n_improved']}/{s['n_configurations']}, "
          f"greedy >=2 {s['n_runs_keep_2']}/{s['n_greedy_runs']}, >=3 {s['n_runs_keep_3']}, max {s['max_accepted']}")
print(f"[TABLE] Wrote {OUTPUT_TEX}")
