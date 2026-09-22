import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from configuration import file_names as fnames
from configuration import regimes
from configuration.determinism import GLOBAL_RNG_SEED
from configuration.experiments import SELECTION_NOISE
from pipeline.experiments.best_average_vs_best_model import (
    training_regimes, regime_labels, problem_arch_pairs,
    best_soup_row, y_score, ranking,
)
from pipeline.experiments.experiment_metrics import selection_gap, soup_gain_over_oracle


# Routes and files definitions...

DATA_CSV = fnames.results_data_csv(SELECTION_NOISE)
FIGURE_PNG = fnames.results_figure_png(SELECTION_NOISE)


# Helpers...

def score_pick_row(training_regime, problem, arch):
    rows = ranking[
        (ranking["training_regime"] == training_regime)
        & (ranking["problem"] == problem)
        & (ranking["arch"] == arch)
        & (ranking["rank_physics"] == 1)
    ]
    if rows.empty:
        return None
    return rows.iloc[0]


def oracle_pick_row(training_regime, problem, arch):
    rows = ranking[
        (ranking["training_regime"] == training_regime)
        & (ranking["problem"] == problem)
        & (ranking["arch"] == arch)
        & (ranking["rank_l2"] == 1)
    ]
    if rows.empty:
        return None
    return rows.iloc[0]


def pool_size(training_regime, problem, arch):
    rows = ranking[
        (ranking["training_regime"] == training_regime)
        & (ranking["problem"] == problem)
        & (ranking["arch"] == arch)
    ]
    return len(rows)


def record(training_regime, problem, arch, score_row, oracle_row, n_ingredients, gap, soup_gain):
    return {
        "training_regime": training_regime,
        "problem": problem,
        "arch": arch,
        "l2_score_pick": score_row["l2_relative_error"],
        "l2_oracle_pick": oracle_row["l2_relative_error"],
        "selection_gap": gap,
        "seed_score_pick": score_row["seed"],
        "seed_oracle_pick": oracle_row["seed"],
        "kendall_tau": score_row["kendall_tau"],
        "kendall_p_value": score_row["kendall_p_value"],
        "n_ingredients": n_ingredients,
        "soup_gain_over_oracle": soup_gain,
    }


# Step (1): loading the data
#────────────────────────────────────────────────────────────────────────────────────────────


# Step (2): regimes/configurations to sweep, and panel 2's categorical x position per regime
#────────────────────────────────────────────────────────────────────────────────────────────

REGIME_X_POSITION = {}
for index, training_regime in enumerate(training_regimes):
    REGIME_X_POSITION[training_regime] = index


if __name__ == "__main__":

    # Step (3): sweep every (`training_regime`, `problem`, `arch`)
    #────────────────────────────────────────────────────────────────────────────────────────────

    data_rows = []

    for training_regime in training_regimes:
        for problem, arch in problem_arch_pairs:
            score_row = score_pick_row(training_regime, problem, arch)
            oracle_row = oracle_pick_row(training_regime, problem, arch)
            if score_row is None or oracle_row is None:
                warnings.warn(
                    f"[SELECTION_NOISE] No ranking rows for {training_regime}/{problem}/{arch} "
                    f"in {fnames.ranking_csv(fnames.INGREDIENTS_ROOT)}; "
                    f"run pipeline/training/ranking.py first. Skipping."
                )
                continue

            gap = selection_gap(score_row["l2_relative_error"], oracle_row["l2_relative_error"])

            soup_row = best_soup_row(training_regime, problem, arch)
            y_soup_vs_oracle = y_score(soup_row, oracle_row["l2_relative_error"])
            soup_gain = soup_gain_over_oracle(y_soup_vs_oracle)

            n_ingredients = pool_size(training_regime, problem, arch)

            data_rows.append(record(
                training_regime, problem, arch, score_row, oracle_row, n_ingredients, gap, soup_gain,
            ))

    results = pd.DataFrame(data_rows)


    # Step (4): persist the CSV
    #────────────────────────────────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
    results.to_csv(DATA_CSV, index=False)


    # Step (5): selection_noise.png
    #   - Panel 1, "selection gap": the noise floor.
    #   - Panel 2, "criterion reliability": how trustworthy the physics score's ranking is in
    #     the first place, one Kendall tau per configuration, jittered by training regime.
    #────────────────────────────────────────────────────────────────────────────────────────────

    # Figure appearance...
    FONT_SANS = ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]
    MATH_FONTSET = "cm"
    AXES_LINEWIDTH = 0.8

    GAP_LABEL = r"$\mathrm{gap} = \log_{10}(e_{L^2}(u_{\mathrm{score}}) / e_{L^2}(u_{\mathrm{oracle}}))$"
    TAU_LABEL = r"Kendall $\tau$ (score vs $L^2$ ranking)"

    GAP_COLOR = "#4c3575"              # dark purple, new
    GAP_ALPHA = 0.75
    BIN_WIDTH = 0.05

    SOUP_TICK_COLOR = "#e8b923"        # gold, new
    SOUP_TICK_LINEWIDTH = 1.4
    SOUP_TICK_BOTTOM = 0.90            # axes-fraction, short tick near the top of panel 1
    SOUP_TICK_TOP = 0.98

    MEAN_LINE_COLOR = "white"          # crosses the tall purple bar; white reads against it
    MEAN_LABEL_COLOR = "0.45"          
    MEAN_LINE_STYLE = "--"
    MEAN_LINE_WIDTH = 1.2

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
    JITTER_WIDTH = 0.12                # x-axis units, panel 2
    MARKER_SIZE = 18                   # points^2, scatter marker area
    LEGEND_MARKER_SIZE = 5
    MARKER_ALPHA = 0.85
    OPEN_MARKER_LINEWIDTH = 1.0
    ZERO_LINE_COLOR = "0.55"
    MEDIAN_LINE_COLOR = "0.45"

    PANEL_WIDTH = 2.35                 # inches, per panel
    PANEL_HEIGHT = 2.6                 # inches
    WSPACE = 0.45                      # horizontal gap between panels
    TOP_MARGIN = 0.35                  # inches reserved above the panels, for the titles
    TICKS_AND_XLABEL_HEIGHT = 0.45     # inches reserved right below the axes, for ticks + xlabel
    LEGEND_GAP = 0.12                  # inches between the xlabel row and the legend row
    LEGEND_ROW_HEIGHT = 0.25           # inches reserved for the legend row itself

    TICK_LABEL_FONTSIZE = 9
    TITLE_FONTSIZE = 9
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

    bottom_margin = TICKS_AND_XLABEL_HEIGHT + LEGEND_GAP + LEGEND_ROW_HEIGHT
    figure_width = 2 * PANEL_WIDTH + WSPACE
    figure_height = PANEL_HEIGHT + TOP_MARGIN + bottom_margin

    fig, (gap_ax, tau_ax) = plt.subplots(
        nrows=1, ncols=2, figsize=(figure_width, figure_height),
        gridspec_kw={"wspace": WSPACE},
    )
    fig.subplots_adjust(
        top=1 - TOP_MARGIN / figure_height,
        bottom=bottom_margin / figure_height,
    )

    # Panel 1: the selection-gap histogram, with the soup's genuine wins over the oracle
    # overlaid as short ticks near the top...
    #────────────────────────────────────────────────────────────────────────────────────────────

    gaps = results["selection_gap"].to_numpy()
    bin_edges = np.arange(0.0, gaps.max() + BIN_WIDTH, BIN_WIDTH)
    gap_ax.hist(gaps, bins=bin_edges, color=GAP_COLOR, alpha=GAP_ALPHA, zorder=2)

    mean_gap = float(gaps.mean())
    gap_ax.axvline(mean_gap, color=MEAN_LINE_COLOR, ls=MEAN_LINE_STYLE, lw=MEAN_LINE_WIDTH, zorder=3)

    gap_ax.text(
        0.97, 0.95, f"mean ≈ {mean_gap:.3f}",
        transform=gap_ax.transAxes,
        fontsize=ANNOTATION_FONTSIZE, color=MEAN_LABEL_COLOR, ha="right", va="top",
    )

    soup_wins = results[results["soup_gain_over_oracle"] > 0]
    for gain in soup_wins["soup_gain_over_oracle"]:
        gap_ax.plot(
            [gain, gain], [SOUP_TICK_BOTTOM, SOUP_TICK_TOP], transform=gap_ax.get_xaxis_transform(),
            color=SOUP_TICK_COLOR, lw=SOUP_TICK_LINEWIDTH, zorder=4,
        )

    gap_ax.set_title("selection gap", fontsize=TITLE_FONTSIZE)
    gap_ax.set_xlabel(GAP_LABEL, fontsize=TICK_LABEL_FONTSIZE)
    gap_ax.set_ylabel("count", fontsize=TICK_LABEL_FONTSIZE)
    gap_ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
    for spine in ("top", "right"):
        gap_ax.spines[spine].set_visible(False)

    # Panel 2: Kendall tau per configuration, jittered by training regime...
    #────────────────────────────────────────────────────────────────────────────────────────────

    rng = np.random.default_rng(GLOBAL_RNG_SEED)

    tau_ax.axhline(0, color=ZERO_LINE_COLOR, lw=0.9, zorder=1)
    median_tau = float(results["kendall_tau"].median())
    tau_ax.axhline(median_tau, color=MEDIAN_LINE_COLOR, ls="--", lw=1.2, zorder=2)

    for training_regime in training_regimes:
        subset = results[results["training_regime"] == training_regime]
        jitter = rng.uniform(-JITTER_WIDTH, JITTER_WIDTH, size=len(subset))
        x = REGIME_X_POSITION[training_regime] + jitter
        significant = (subset["kendall_p_value"] < 0.05).to_numpy()
        color = SOUP_SHADE[training_regime]
        marker = REGIME_MARKER[training_regime]

        tau_ax.scatter(
            x[significant], subset["kendall_tau"].to_numpy()[significant],
            marker=marker, s=MARKER_SIZE, color=color, alpha=MARKER_ALPHA, linewidths=0, zorder=3,
        )
        tau_ax.scatter(
            x[~significant], subset["kendall_tau"].to_numpy()[~significant],
            marker=marker, s=MARKER_SIZE, facecolors="none", edgecolors=color,
            alpha=MARKER_ALPHA, linewidths=OPEN_MARKER_LINEWIDTH, zorder=3,
        )

    tau_ax.set_title("criterion reliability", fontsize=TITLE_FONTSIZE)
    tau_ax.set_xticks(list(REGIME_X_POSITION.values()))
    tau_ax.set_xticklabels([regime_labels[training_regime] for training_regime in training_regimes])
    tau_ax.set_xlim(-0.5, len(training_regimes) - 0.5)
    tau_ax.set_ylabel(TAU_LABEL, fontsize=TICK_LABEL_FONTSIZE)
    tau_ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
    for spine in ("top", "right"):
        tau_ax.spines[spine].set_visible(False)

    # Legend, in the reserved bottom row...
    #────────────────────────────────────────────────────────────────────────────────────────────

    legend_handles = [
        Patch(facecolor=GAP_COLOR, alpha=GAP_ALPHA, label="selection gap"),
        Line2D([], [], color=SOUP_TICK_COLOR, marker="|", linestyle="", ms=10, mew=SOUP_TICK_LINEWIDTH,
               label="soup gain over oracle"),
        Line2D([], [], color="0.35", marker="o", lw=0, ms=LEGEND_MARKER_SIZE, label="p < 0.05"),
        Line2D([], [], color="0.35", marker="o", lw=0, ms=LEGEND_MARKER_SIZE, markerfacecolor="none",
               markeredgewidth=OPEN_MARKER_LINEWIDTH, label=r"p $\geq$ 0.05"),
    ]
    fig.legend(
        handles=legend_handles, fontsize=LEGEND_FONTSIZE, loc="center",
        bbox_to_anchor=(0.5, 0.5 * LEGEND_ROW_HEIGHT / figure_height), ncol=4, frameon=False,
        handletextpad=0.5, columnspacing=1.3, handlelength=1.8,
    )

    # Saving figure...
    os.makedirs(os.path.dirname(FIGURE_PNG), exist_ok=True)
    plt.savefig(FIGURE_PNG, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=SAVE_PAD)
    plt.close(fig)
