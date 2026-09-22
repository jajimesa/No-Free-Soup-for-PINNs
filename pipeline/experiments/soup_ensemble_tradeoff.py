import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import pandas as pd

from configuration import file_names as fnames
from configuration import regimes
from configuration.experiments import SOUP_ENSEMBLE_TRADEOFF, SELECTION_NOISE
from pipeline.experiments.best_average_vs_best_model import (
    training_regimes, regime_labels, problem_arch_pairs,
    best_individual_l2_error, best_soup_row, best_ensemble_row, y_score,
)
from pipeline.experiments.experiment_metrics import ensemble_gain, spearman_rho


# Routes and files definitions...

SELECTION_NOISE_CSV = fnames.results_data_csv(SELECTION_NOISE)

DATA_CSV = fnames.results_data_csv(SOUP_ENSEMBLE_TRADEOFF)
FIGURE_PNG = fnames.results_figure_png(SOUP_ENSEMBLE_TRADEOFF)


# Helpers...

def winner_identity(winner_row):
    if winner_row is None:
        return "", "", "", "", "", float("nan")
    return (
        winner_row["soup_regime"], winner_row["matching_type"], winner_row["soup_type"],
        winner_row["k_sweep"], winner_row["seeds"], winner_row["l2_relative_error"],
    )


def record(training_regime, problem, arch, best_individual_l2, soup_row, ensemble_row, y_soup, y_ensemble, gain):
    winner_soup_regime, winner_soup_matching_type, winner_soup_soup_type, \
        winner_soup_k_sweep, winner_soup_seeds, l2_soup = winner_identity(soup_row)
    winner_ensemble_regime, winner_ensemble_matching_type, winner_ensemble_soup_type, \
        winner_ensemble_k_sweep, winner_ensemble_seeds, l2_ensemble = winner_identity(ensemble_row)
    return {
        "training_regime": training_regime,
        "problem": problem,
        "arch": arch,
        "y_soup": y_soup,
        "y_ensemble": y_ensemble,
        "ensemble_gain": gain,
        "l2_best_individual": best_individual_l2,
        "l2_soup": l2_soup,
        "l2_ensemble": l2_ensemble,
        "winner_soup_regime": winner_soup_regime,
        "winner_soup_matching_type": winner_soup_matching_type,
        "winner_soup_soup_type": winner_soup_soup_type,
        "winner_soup_k_sweep": winner_soup_k_sweep,
        "winner_soup_seeds": winner_soup_seeds,
        "winner_ensemble_regime": winner_ensemble_regime,
        "winner_ensemble_matching_type": winner_ensemble_matching_type,
        "winner_ensemble_soup_type": winner_ensemble_soup_type,
        "winner_ensemble_k_sweep": winner_ensemble_k_sweep,
        "winner_ensemble_seeds": winner_ensemble_seeds,
    }


# Step (1): loading the data
#────────────────────────────────────────────────────────────────────────────────────────────

if not os.path.isfile(SELECTION_NOISE_CSV):
    warnings.warn(
        f"[SOUP_ENSEMBLE_TRADEOFF] {SELECTION_NOISE_CSV} not found; "
        f"run pipeline/experiments/selection_noise.py first."
    )
    sys.exit(0)

selection_noise = pd.read_csv(SELECTION_NOISE_CSV)

SELECTION_NOISE_BAND = float(selection_noise["selection_gap"].mean())


# Step (2): regimes and configurations to sweep
#────────────────────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":

    # Step (3): sweep every (`training_regime`, `problem`, `arch`)
    #────────────────────────────────────────────────────────────────────────────────────────────

    data_rows = []

    for training_regime in training_regimes:
        for problem, arch in problem_arch_pairs:
            best_individual_l2 = best_individual_l2_error(training_regime, problem, arch)

            soup_row = best_soup_row(training_regime, problem, arch)
            y_soup = y_score(soup_row, best_individual_l2)

            ensemble_row = best_ensemble_row(training_regime, problem, arch)
            y_ensemble = y_score(ensemble_row, best_individual_l2)
            gain = ensemble_gain(y_ensemble)

            data_rows.append(record(
                training_regime, problem, arch, best_individual_l2,
                soup_row, ensemble_row, y_soup, y_ensemble, gain,
            ))

    results = pd.DataFrame(data_rows)


    # Step (3b): Spearman rho (soup damage vs. ensemble gain) per training regime, repeated
    # on every row of that regime.
    #────────────────────────────────────────────────────────────────────────────────────────────

    results["spearman_rho"] = float("nan")
    results["n_configs"] = 0

    for training_regime in training_regimes:
        regime_mask = results["training_regime"] == training_regime
        valid = results[regime_mask].dropna(subset=["y_soup", "ensemble_gain"])

        n_configs = len(valid)
        if n_configs >= 2:
            rho = spearman_rho(valid["y_soup"], valid["ensemble_gain"])
        else:
            rho = float("nan")

        results.loc[regime_mask, "spearman_rho"] = rho
        results.loc[regime_mask, "n_configs"] = n_configs


    # Step (3c): the row-set-level global value (every regime pooled), appended as one final
    # row so the CSV carries the same number the figure annotates without recomputation.
    #────────────────────────────────────────────────────────────────────────────────────────────

    valid_all = results.dropna(subset=["y_soup", "ensemble_gain"])
    global_n = len(valid_all)
    if global_n >= 2:
        global_rho = spearman_rho(valid_all["y_soup"], valid_all["ensemble_gain"])
    else:
        global_rho = float("nan")

    global_row = {}
    for column in results.columns:
        global_row[column] = ""
    for column in ("y_soup", "y_ensemble", "ensemble_gain", "l2_best_individual", "l2_soup", "l2_ensemble"):
        global_row[column] = float("nan")
    global_row["training_regime"] = "all"
    global_row["spearman_rho"] = global_rho
    global_row["n_configs"] = global_n

    results = pd.concat([results, pd.DataFrame([global_row])], ignore_index=True)


    # Step (4): persist the CSV
    #────────────────────────────────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
    results.to_csv(DATA_CSV, index=False)


    # Step (5): soup_ensemble_tradeoff.png
    #   - Single panel: x = soup damage, y = ensemble gain. Colour AND shape both encode
    #     training regime (the axes already mix a soup quantity and an ensemble quantity, so
    #     there is no second factor left to spend colour on).
    #────────────────────────────────────────────────────────────────────────────────────────────

    # Figure appearance...
    FONT_SANS = ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]
    MATH_FONTSET = "cm"
    AXES_LINEWIDTH = 0.8

    Y_SCORE_LABEL = r"$y(u) = \log_{10}(e_{L^2}(u) / e_{L^2}(u_{\mathrm{best}}))$"
    Y_GAIN_LABEL = r"ensemble gain, $-y(\bar{u})$"

    SOUP_SHADE = {
        regimes.TRAINING_REGIME_INDEPENDENT: "#8c0d16",
        regimes.TRAINING_REGIME_EARLY: "#c1121f",
        regimes.TRAINING_REGIME_LATE: "#f2adb2",
    }
    REGIME_MARKER = {
        regimes.TRAINING_REGIME_INDEPENDENT: "o",
        regimes.TRAINING_REGIME_EARLY: "^",
        regimes.TRAINING_REGIME_LATE: "s",
    }

    MARKER_SIZE = 18                   # points^2, scatter marker area
    LEGEND_MARKER_SIZE = 5
    MARKER_ALPHA = 0.85

    QUADRANT_COLOR = {
        "both": "#009E73",                 # x<0, y>0: soup AND ensemble both beat the best ingredient
        "ensemble_only": "#0072B2",        # x>0, y>0: only the ensemble beats it
        "neither": "#E69F00",              # x>0, y<0: neither beats it
        "soup_beats_ensemble": "#CC79A7",  # x<0, y<0: the soup even beats the ensemble
    }
    QUADRANT_LABEL = {
        "both": "both improve",
        "ensemble_only": "ensemble only",
        "neither": "neither improves",
        "soup_beats_ensemble": "soup beats ensemble",
    }
    QUADRANT_FILL_ALPHA = 0.15
    QUADRANT_ORDER = ("both", "ensemble_only", "neither", "soup_beats_ensemble")

    NOISE_BAND_LINESTYLE = ":"
    NOISE_BAND_LINEWIDTH = 0.9

    FIGURE_SIZE = (3.3, 3.05)          # inches, single-column width

    TICK_LABEL_FONTSIZE = 9
    LEGEND_FONTSIZE = 9
    ANNOTATION_FONTSIZE = 7

    FIGURE_DPI = 300
    SAVE_PAD = 0.02                    # inches kept around the trimmed bounding box

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_SANS,
        "mathtext.fontset": MATH_FONTSET,
        "axes.linewidth": AXES_LINEWIDTH,
    })

    plot_data = results[results["training_regime"] != "all"].dropna(subset=["y_soup", "ensemble_gain"])

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    ax.axhline(0, color="0.55", lw=0.9, zorder=1)
    ax.axvline(0, color="0.55", lw=0.9, zorder=1)
    ax.axvline(-SELECTION_NOISE_BAND, color="0.55", ls=NOISE_BAND_LINESTYLE, lw=NOISE_BAND_LINEWIDTH, alpha=0.9, zorder=2)
    ax.axvline(SELECTION_NOISE_BAND, color="0.55", ls=NOISE_BAND_LINESTYLE, lw=NOISE_BAND_LINEWIDTH, alpha=0.9, zorder=2)

    for training_regime in training_regimes:
        subset = plot_data[plot_data["training_regime"] == training_regime]
        ax.scatter(
            subset["y_soup"], subset["ensemble_gain"],
            marker=REGIME_MARKER[training_regime], s=MARKER_SIZE, color=SOUP_SHADE[training_regime],
            alpha=MARKER_ALPHA, linewidths=0, zorder=4,
        )

    ax.set_xlabel(Y_SCORE_LABEL, fontsize=TICK_LABEL_FONTSIZE)
    ax.set_ylabel(Y_GAIN_LABEL, fontsize=TICK_LABEL_FONTSIZE)
    ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    quadrant_rects = {}
    if xlim[0] < 0 and ylim[1] > 0:
        quadrant_rects["both"] = ((xlim[0], 0), -xlim[0], ylim[1])
    if xlim[1] > 0 and ylim[1] > 0:
        quadrant_rects["ensemble_only"] = ((0, 0), xlim[1], ylim[1])
    if xlim[1] > 0 and ylim[0] < 0:
        quadrant_rects["neither"] = ((0, ylim[0]), xlim[1], -ylim[0])
    if xlim[0] < 0 and ylim[0] < 0:
        quadrant_rects["soup_beats_ensemble"] = ((xlim[0], ylim[0]), -xlim[0], -ylim[0])

    for key, (xy, width, height) in quadrant_rects.items():
        ax.add_patch(Rectangle(
            xy, width, height,
            facecolor=QUADRANT_COLOR[key], alpha=QUADRANT_FILL_ALPHA, zorder=0, linewidth=0,
        ))

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    ax.text(
        0.97, 0.10, f"±{SELECTION_NOISE_BAND:.3f} selection noise",
        transform=ax.transAxes,
        fontsize=ANNOTATION_FONTSIZE, color="0.45", ha="right", va="bottom",
    )
    ax.text(
        0.97, 0.03, rf"global $\rho$ = {global_rho:.2f}",
        transform=ax.transAxes, fontsize=ANNOTATION_FONTSIZE, color="0.35",
        ha="right", va="bottom",
    )

    regime_handles = []
    regime_names = []
    for training_regime in training_regimes:
        regime_handles.append(Line2D(
            [], [], color=SOUP_SHADE[training_regime], lw=0,
            marker=REGIME_MARKER[training_regime], ms=LEGEND_MARKER_SIZE,
        ))
        regime_names.append(regime_labels[training_regime])
    regime_legend = ax.legend(
        regime_handles, regime_names, fontsize=LEGEND_FONTSIZE,
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
        handletextpad=0.5, columnspacing=1.3, handlelength=1.8, borderpad=0.0,
    )
    ax.add_artist(regime_legend)

    quadrant_handles = []
    quadrant_names = []
    for key in QUADRANT_ORDER:
        quadrant_handles.append(Patch(facecolor=QUADRANT_COLOR[key], alpha=QUADRANT_FILL_ALPHA))
        quadrant_names.append(QUADRANT_LABEL[key])
    quadrant_legend = ax.legend(
        quadrant_handles, quadrant_names, fontsize=LEGEND_FONTSIZE,
        loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False,
        handletextpad=0.5, columnspacing=1.3, handlelength=1.8, borderpad=0.0,
    )

    os.makedirs(os.path.dirname(FIGURE_PNG), exist_ok=True)
    plt.savefig(
        FIGURE_PNG, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=SAVE_PAD,
        bbox_extra_artists=[regime_legend, quadrant_legend],
    )
    plt.close(fig)
