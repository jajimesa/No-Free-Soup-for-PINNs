import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from configuration import file_names as fnames
from configuration import regimes
from configuration.experiments import LOSS_BARRIER, SOUP_VS_BARRIER
from pipeline.experiments.best_average_vs_best_model import (
    training_regimes, regime_labels, problem_arch_pairs,
    best_individual_l2_error, best_soup_row, y_score,
)
from pipeline.experiments.experiment_metrics import relative_loss_barrier


# Routes and files definitions...

LOSS_BARRIER_CSV = fnames.results_data_csv(LOSS_BARRIER)

DATA_CSV = fnames.results_data_csv(SOUP_VS_BARRIER)
FIGURE_PNG = fnames.results_figure_png(SOUP_VS_BARRIER)


# Helpers...

_LINEAR_PROBLEMS = {"convection", "heat", "helmholtz"}
NONLINEAR_PROBLEMS = {"burgers", "allen_cahn", "schrodinger"}

def _linearity_of(problem):
    base = problem[:-3] if problem.endswith("_hc") else problem
    if base in _LINEAR_PROBLEMS:
        return "linear"
    return "nonlinear"

def _constraint_of(problem):
    if problem.endswith("_hc"):
        return "hard-constrained"
    return "soft-constrained"

BARRIER_METHODS = (
    (regimes.SOUP_REGIME_NAIVE, ""),
    (regimes.SOUP_REGIME_GITREBASIN, regimes.WEIGHT_MATCHING),
    (regimes.SOUP_REGIME_GITREBASIN, regimes.ACTIVATION_MATCHING),
    (regimes.SOUP_REGIME_SIGNREBASIN, regimes.WEIGHT_MATCHING),
    (regimes.SOUP_REGIME_SIGNREBASIN, regimes.ACTIVATION_MATCHING),
)

def barrier_summary(training_regime, problem, arch):
    """
    Relative loss barrier (experiment_metrics.relative_loss_barrier) for each of the
    BARRIER_METHODS available for this configuration, in units of the worse of the pair's
    two endpoints, so that 0 is the linear mode connectivity threshold. Returns the minimum
    (the best shot weight averaging gets) and the median, plus the method that achieved the
    minimum.
    """
    rows = loss_barrier[
        (loss_barrier["training_regime"] == training_regime)
        & (loss_barrier["problem"] == problem)
        & (loss_barrier["arch"] == arch)
    ]

    relative_values = []
    methods = []
    for soup_regime, matching_type in BARRIER_METHODS:
        method_rows = rows[(rows["soup_regime"] == soup_regime) & (rows["matching_type"] == matching_type)]
        if method_rows.empty:
            continue
        row = method_rows.iloc[0]

        peak_loss = max(float(loss) for loss in row["losses"].split(", "))
        relative_value = relative_loss_barrier(peak_loss, row["loss_i"], row["loss_j"])
        relative_values.append(float(relative_value))
        methods.append((soup_regime, matching_type))

    if not relative_values:
        return {
            "barrier_best": float("nan"), "barrier_median": float("nan"),
            "barrier_best_method": "", "barrier_best_matching_type": "",
        }

    best_index = int(np.argmin(relative_values))
    return {
        "barrier_best": relative_values[best_index],
        "barrier_median": float(np.median(relative_values)),
        "barrier_best_method": methods[best_index][0],
        "barrier_best_matching_type": methods[best_index][1],
    }

def record(training_regime, problem, arch, barrier_info, y, winner_row, best_individual_l2_error):
    if winner_row is None:
        winner_soup_regime, winner_matching_type, winner_soup_type = "", "", ""
        winner_k_sweep, l2_winner = "", float("nan")
    else:
        winner_soup_regime = winner_row["soup_regime"]
        winner_matching_type = winner_row["matching_type"]
        winner_soup_type = winner_row["soup_type"]
        winner_k_sweep = winner_row["k_sweep"]
        l2_winner = winner_row["l2_relative_error"]
    return {
        "training_regime": training_regime,
        "problem": problem,
        "arch": arch,
        "linearity": _linearity_of(problem),
        "constraint": _constraint_of(problem),
        "barrier_best": barrier_info["barrier_best"],
        "barrier_median": barrier_info["barrier_median"],
        "barrier_best_method": barrier_info["barrier_best_method"],
        "barrier_best_matching_type": barrier_info["barrier_best_matching_type"],
        "y_soup": y,
        "l2_best_individual": best_individual_l2_error,
        "l2_soup": l2_winner,
        "winner_soup_regime": winner_soup_regime,
        "winner_matching_type": winner_matching_type,
        "winner_soup_type": winner_soup_type,
        "winner_k_sweep": winner_k_sweep,
    }


# Step (1): loading the data
#────────────────────────────────────────────────────────────────────────────────────────────

if not os.path.isfile(LOSS_BARRIER_CSV):
    warnings.warn(
        f"[SOUP_VS_BARRIER] {LOSS_BARRIER_CSV} not found; run pipeline/experiments/loss_barrier.py first."
    )
    sys.exit(0)

loss_barrier = pd.read_csv(LOSS_BARRIER_CSV, keep_default_na=False)


# Step (2): linearity ordering shared by the sweep and the figure's shape legend
#────────────────────────────────────────────────────────────────────────────────────────────

linearity_order = ("linear", "nonlinear")


if __name__ == "__main__":

    # Step (3): sweep every (`training_regime`, `problem`, `arch`)
    #────────────────────────────────────────────────────────────────────────────────────────────

    data_rows = []

    for training_regime in training_regimes:
        for problem, arch in problem_arch_pairs:
            barrier_info = barrier_summary(training_regime, problem, arch)

            best_individual_l2 = best_individual_l2_error(training_regime, problem, arch)
            soup_row = best_soup_row(training_regime, problem, arch)
            y_soup = y_score(soup_row, best_individual_l2)

            data_rows.append(record(training_regime, problem, arch, barrier_info, y_soup, soup_row, best_individual_l2))

    results = pd.DataFrame(data_rows)


    # Step (3b): Pearson r per training regime, repeated on every row of that regime
    #────────────────────────────────────────────────────────────────────────────────────────────

    results["pearson_r"] = float("nan")
    results["n_configs"] = 0

    for training_regime in training_regimes:
        regime_mask = results["training_regime"] == training_regime
        valid = results[regime_mask].dropna(subset=["barrier_best", "y_soup"])

        n_configs = len(valid)
        if n_configs >= 2:
            pearson_r = float(np.corrcoef(valid["barrier_best"], valid["y_soup"])[0, 1])
        else:
            pearson_r = float("nan")

        results.loc[regime_mask, "pearson_r"] = pearson_r
        results.loc[regime_mask, "n_configs"] = n_configs


    # Step (4): persist the CSV
    #────────────────────────────────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
    results.to_csv(DATA_CSV, index=False)


    # Step (5): soup_vs_barrier.png
    #────────────────────────────────────────────────────────────────────────────────────────────

    # Figure appearance...
    FONT_SANS = ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]
    MATH_FONTSET = "cm"
    AXES_LINEWIDTH = 0.8

    X_LABEL = r"$\log_{10}\!\left(1 + B(\boldsymbol{\theta}_i,\boldsymbol{\theta}_j)\;/\;\max\left(\mathcal{L}(\boldsymbol{\theta}_i),\mathcal{L}(\boldsymbol{\theta}_j)\right)\right)$"
    Y_SCORE_LABEL = r"$y(u) = \log_{10}(e_{L^2}(u) / e_{L^2}(u_{\mathrm{best}}))$"

    LINEARITY_COLOR = {"linear": "#E69F00", "nonlinear": "#009E73"}  # colourblind-safe (Okabe-Ito)
    REGIME_MARKER = {
        regimes.TRAINING_REGIME_INDEPENDENT: "o",
        regimes.TRAINING_REGIME_EARLY: "^",
        regimes.TRAINING_REGIME_LATE: "s",
    }

    REGIME_COLOR = {
        regimes.TRAINING_REGIME_INDEPENDENT: "#0077BB",
        regimes.TRAINING_REGIME_EARLY: "#EE3377",
        regimes.TRAINING_REGIME_LATE: "#33BBEE",
    }
    REGIME_LINESTYLE = {
        regimes.TRAINING_REGIME_INDEPENDENT: "-",
        regimes.TRAINING_REGIME_EARLY: ":",
        regimes.TRAINING_REGIME_LATE: "--",
    }

    MARKER_SIZE = 18                   # points^2, scatter marker area
    LEGEND_MARKER_SIZE = 5
    MARKER_ALPHA = 0.85
    OLS_LINEWIDTH = 1.2

    FIGURE_SIZE = (3.3, 3.05)          # inches, single-column width

    TICK_LABEL_FONTSIZE = 9
    LEGEND_FONTSIZE = 9

    FIGURE_DPI = 300
    SAVE_PAD = 0.02                    # inches kept around the trimmed bounding box

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_SANS,
        "mathtext.fontset": MATH_FONTSET,
        "axes.linewidth": AXES_LINEWIDTH,
    })

    plot_data = results.dropna(subset=["barrier_best", "y_soup"])

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.axhline(0, color="0.55", lw=0.9, zorder=1)

    for training_regime in training_regimes:
        regime_data = plot_data[plot_data["training_regime"] == training_regime]
        color = REGIME_COLOR[training_regime]

        for linearity in linearity_order:
            subset = regime_data[regime_data["linearity"] == linearity]
            if subset.empty:
                continue
            ax.scatter(
                subset["barrier_best"], subset["y_soup"],
                marker=REGIME_MARKER[training_regime], s=MARKER_SIZE, color=LINEARITY_COLOR[linearity],
                alpha=MARKER_ALPHA, linewidths=0, zorder=3,
            )

        if len(regime_data) >= 2:
            slope, intercept = np.polyfit(regime_data["barrier_best"], regime_data["y_soup"], 1)
            x_line = np.array([regime_data["barrier_best"].min(), regime_data["barrier_best"].max()])
            ax.plot(
                x_line, slope * x_line + intercept,
                ls=REGIME_LINESTYLE[training_regime], lw=OLS_LINEWIDTH, color=color, zorder=2,
            )

    ax.set_xlabel(X_LABEL, fontsize=TICK_LABEL_FONTSIZE)
    ax.set_ylabel(Y_SCORE_LABEL, fontsize=TICK_LABEL_FONTSIZE)
    ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    linearity_handles = []
    for linearity in linearity_order:
        linearity_handles.append(Line2D(
            [], [], color=LINEARITY_COLOR[linearity], lw=0,
            marker="o", ms=LEGEND_MARKER_SIZE,
        ))
    linearity_legend = ax.legend(
        linearity_handles, linearity_order, fontsize=LEGEND_FONTSIZE,
        loc="upper left", bbox_to_anchor=(0.0, 0.95), frameon=False,
        handletextpad=0.5, columnspacing=1.3, handlelength=1.8,
    )
    ax.add_artist(linearity_legend)

    regime_handles = []
    regime_names = []
    for training_regime in training_regimes:
        regime_handles.append(Line2D(
            [], [], color=REGIME_COLOR[training_regime], lw=0,
            marker=REGIME_MARKER[training_regime], ms=LEGEND_MARKER_SIZE,
        ))
        regime_names.append(regime_labels[training_regime])
    ax.legend(
        regime_handles, regime_names, fontsize=LEGEND_FONTSIZE,
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
        handletextpad=0.5, columnspacing=1.3, handlelength=1.8, borderpad=0.0,
    )

    # Saving figure...
    os.makedirs(os.path.dirname(FIGURE_PNG), exist_ok=True)
    plt.savefig(FIGURE_PNG, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=SAVE_PAD)
    plt.close(fig)
