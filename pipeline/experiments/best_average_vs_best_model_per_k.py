import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd

from configuration import file_names as fnames
from configuration import regimes
from configuration.experiments import BEST_AVERAGE_VS_BEST_MODEL_PER_K, APPENDIX_SUFFIX
from pipeline.experiments.best_average_vs_best_model import (
    training_regimes, regime_labels, problem_arch_pairs,
    best_individual_l2_error, y_score,
)


# Routes and files definitions...

SOUPS_CSV = fnames.soups_csv(fnames.SOUPS_ROOT)
GREEDY_HISTORY_CSV = fnames.greedy_history_csv(fnames.SOUPS_ROOT)

DATA_CSV = fnames.results_data_csv(BEST_AVERAGE_VS_BEST_MODEL_PER_K)
FIGURE_PNG = fnames.results_figure_png(BEST_AVERAGE_VS_BEST_MODEL_PER_K)
FIGURE_APX_PNG = fnames.results_figure_png(BEST_AVERAGE_VS_BEST_MODEL_PER_K, suffix=APPENDIX_SUFFIX)


# Helpers...

def best_soup_row_at_k(training_regime, problem, arch, k):
    candidates = soups[
        (soups["training_regime"] == training_regime)
        & (soups["problem"] == problem)
        & (soups["arch"] == arch)
        & (soups["soup_regime"] != regimes.SOUP_REGIME_ENSEMBLE)
        & (soups["ranking_criterion"] == regimes.RANKING_CRITERION_PHYSICS)
        & (soups["k_sweep"] == k)
    ]
    if candidates.empty:
        return None
    return candidates.loc[candidates["l2_relative_error"].idxmin()]


def best_ensemble_row_at_k(training_regime, problem, arch, k):
    candidates = soups[
        (soups["training_regime"] == training_regime)
        & (soups["problem"] == problem)
        & (soups["arch"] == arch)
        & (soups["soup_regime"] == regimes.SOUP_REGIME_ENSEMBLE)
        & (soups["ranking_criterion"] == regimes.RANKING_CRITERION_L2)
        & (soups["k_sweep"] == k)
    ]
    if candidates.empty:
        return None
    return candidates.loc[candidates["l2_relative_error"].idxmin()]


def record(problem, arch, training_regime, k, track, y, winner_row, best_individual_l2_error):
    if winner_row is None:
        winner_soup_regime, winner_matching_type, winner_soup_type = "", "", ""
        winner_seeds, l2_winner = "", float("nan")
    else:
        winner_soup_regime = winner_row["soup_regime"]
        winner_matching_type = winner_row["matching_type"]
        winner_soup_type = winner_row["soup_type"]
        winner_seeds = winner_row["seeds"]
        l2_winner = winner_row["l2_relative_error"]
    return {
        "problem": problem,
        "arch": arch,
        "training_regime": training_regime,
        "k": k,
        "track": track,
        "y": y,
        "l2_best_individual": best_individual_l2_error,
        "l2_winner": l2_winner,
        "winner_soup_regime": winner_soup_regime,
        "winner_matching_type": winner_matching_type,
        "winner_soup_type": winner_soup_type,
        "winner_seeds": winner_seeds,
    }


# Step (1): loading the data
#────────────────────────────────────────────────────────────────────────────────────────────

soups = pd.read_csv(SOUPS_CSV)
greedy_history = pd.read_csv(GREEDY_HISTORY_CSV)

greedy_join_columns = [
    "training_regime", "soup_regime", "matching_type",
    "problem", "arch", "ranking_criterion", "k_sweep",
]
uniform_soups = soups[soups["soup_type"] == regimes.SOUP_TYPE_UNIFORM]
greedy_soups = soups[soups["soup_type"] == regimes.SOUP_TYPE_GREEDY]
greedy_soups = greedy_soups.merge(
    greedy_history[greedy_join_columns + ["num_accepted"]],
    on=greedy_join_columns, how="inner",
)
greedy_soups = greedy_soups[greedy_soups["num_accepted"] > 1]
greedy_soups = greedy_soups.drop(columns=["num_accepted"])

soups = pd.concat([uniform_soups, greedy_soups], ignore_index=True)

N = int(soups["k_sweep"].max())  # derived from the data, not hardcoded


# Step (2): tracks (columns within each panel) and the k range (x-axis)
#────────────────────────────────────────────────────────────────────────────────────────────

tracks = ("soup", "ensemble")
ingredient_counts = list(range(1, N + 1))


if __name__ == "__main__":

    # Step (3): sweep every (`problem`, `arch`, `training_regime`, `k`)
    #────────────────────────────────────────────────────────────────────────────────────────────

    data_rows = []

    for problem, arch in problem_arch_pairs:
        for training_regime in training_regimes:
            best_individual_l2 = best_individual_l2_error(training_regime, problem, arch)

            for k in ingredient_counts:
                soup_row = best_soup_row_at_k(training_regime, problem, arch, k)
                y_soup = y_score(soup_row, best_individual_l2)
                data_rows.append(record(problem, arch, training_regime, k, "soup", y_soup, soup_row, best_individual_l2))

                ensemble_row = best_ensemble_row_at_k(training_regime, problem, arch, k)
                y_ensemble = y_score(ensemble_row, best_individual_l2)
                data_rows.append(record(problem, arch, training_regime, k, "ensemble", y_ensemble, ensemble_row, best_individual_l2))


    # Step (4): persist the raw CSV
    #   - Records who won each (problem, arch, training_regime, k, track) cell; the figure
    #     derives its own median/IQR/5-95% view from this in memory, it won't be persisted again.
    #────────────────────────────────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
    results = pd.DataFrame(data_rows)
    results.to_csv(DATA_CSV, index=False)


    # Step (4b): aggregating y(u,k) across every (problem, arch) pair, per (training_regime, track)
    #────────────────────────────────────────────────────────────────────────────────────────────

    curves = {}
    for training_regime in training_regimes:
        for track in tracks:
            subset = results[(results["training_regime"] == training_regime) & (results["track"] == track)]
            s = subset.groupby("k")["y"]
            stats = pd.DataFrame({
                "med": s.median(), "q25": s.quantile(0.25), "q75": s.quantile(0.75),
                "q05": s.quantile(0.05), "q95": s.quantile(0.95),
            })
            curves[(training_regime, track)] = stats.reindex(ingredient_counts)


    # Step (5): the figures.
    #────────────────────────────────────────────────────────────────────────────────────────────

    # Figure appearance...
    FONT_SANS = ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]
    MATH_FONTSET = "cm"
    AXES_LINEWIDTH = 0.8

    X_LABEL = "number of ingredients, $k$"
    Y_SCORE_LABEL = r"$y(u) = \log_{10}(e_{L^2}(u) / e_{L^2}(u_{\mathrm{best}}))$"

    TRACK_DARK = {"soup": "#8c0d16", "ensemble": "#1a5c96"}

    LINE_WIDTH = 2.0
    MARKER_SIZE = 4.5
    IQR_ALPHA = 0.18
    PCTL_LINESTYLE = ":"
    PCTL_LINEWIDTH = 0.9

    SHOW_PERCENTILE_BAND = True

    PANEL_WIDTH = 2.35                 # inches, per regime panel
    PANEL_HEIGHT = 2.6                 # inches
    WSPACE = 0.08                      # horizontal gap between panels
    HSPACE = 0.12                      # vertical gap between rows (extended figure only)
    TOP_MARGIN = 0.1                   # inches reserved above the panels, for the titles
    TITLE_INSET = 3                    # points the titles are lowered into the axes area
    TICKS_AND_XLABEL_HEIGHT = 0.45     # inches reserved right below the axes, for ticks + xlabel
    LEGEND_GAP = 0.03                  # inches between the xlabel row and the legend row
    LEGEND_ROW_HEIGHT = 0.15           # inches reserved for the legend row itself

    TICK_LABEL_FONTSIZE = 9
    TITLE_FONTSIZE = 9
    ROW_LABEL_FONTSIZE = 8
    LEGEND_FONTSIZE = 9

    TITLE_KWARGS = {"fontsize": TITLE_FONTSIZE, "y": 1.0, "pad": -TITLE_INSET}  # explicit y stops matplotlib raising titles above the axes

    FIGURE_DPI = 300
    SAVE_PAD = 0.02                    # inches kept around the trimmed bounding box

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_SANS,
        "mathtext.fontset": MATH_FONTSET,
        "axes.linewidth": AXES_LINEWIDTH,
    })

    bottom_margin = TICKS_AND_XLABEL_HEIGHT + LEGEND_GAP + LEGEND_ROW_HEIGHT
    figure_width = 3 * PANEL_WIDTH + 2 * WSPACE

    legend_handles = [
        Line2D([], [], color=TRACK_DARK["soup"], lw=LINE_WIDTH, marker="o", ms=MARKER_SIZE, label="soup"),
        Line2D([], [], color=TRACK_DARK["ensemble"], lw=LINE_WIDTH, marker="o", ms=MARKER_SIZE, label="ensemble"),
        Patch(facecolor="0.45", alpha=IQR_ALPHA, label="IQR"),
    ]
    if SHOW_PERCENTILE_BAND:
        legend_handles.append(
            Line2D([], [], color="0.45", ls=PCTL_LINESTYLE, lw=PCTL_LINEWIDTH, label="5-95%")
        )

    def render_panel(ax, training_regime, tracks_to_draw):
        ax.axhline(0, color="0.55", lw=0.9, zorder=1)
        for track in tracks_to_draw:
            s = curves[(training_regime, track)]
            color = TRACK_DARK[track]

            ax.fill_between(s.index, s["q25"], s["q75"], color=color, alpha=IQR_ALPHA, lw=0, zorder=2)
            if SHOW_PERCENTILE_BAND:
                ax.plot(s.index, s["q05"], ls=PCTL_LINESTYLE, color=color, lw=PCTL_LINEWIDTH, alpha=0.9, zorder=2)
                ax.plot(s.index, s["q95"], ls=PCTL_LINESTYLE, color=color, lw=PCTL_LINEWIDTH, alpha=0.9, zorder=2)
            ax.plot(s.index, s["med"], "-", color=color, lw=LINE_WIDTH, zorder=3)
            ax.plot(s.index, s["med"], ls="", marker="o", ms=MARKER_SIZE, color=color, zorder=4)

        ax.set_xticks(ingredient_counts)
        ax.set_xlim(0.75, N + 0.35)
        ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    # Step (5a): the compact figure.
    #────────────────────────────────────────────────────────────────────────────────────────────

    figure_height = PANEL_HEIGHT + TOP_MARGIN + bottom_margin
    fig, axes = plt.subplots(
        nrows=1, ncols=3, figsize=(figure_width, figure_height),
        sharey=True, gridspec_kw={"wspace": WSPACE},
    )
    fig.subplots_adjust(
        top=1 - TOP_MARGIN / figure_height,
        bottom=bottom_margin / figure_height,
    )

    for ax, training_regime in zip(axes, training_regimes):
        render_panel(ax, training_regime, tracks)
        ax.set_title(regime_labels[training_regime], **TITLE_KWARGS)

    axes[1].set_xlabel(X_LABEL, fontsize=TICK_LABEL_FONTSIZE)
    axes[0].set_ylabel(Y_SCORE_LABEL, fontsize=TICK_LABEL_FONTSIZE)

    fig.legend(
        handles=legend_handles, fontsize=LEGEND_FONTSIZE, loc="center",
        bbox_to_anchor=(0.5, 0.5 * LEGEND_ROW_HEIGHT / figure_height), ncol=len(legend_handles), frameon=False,
        handletextpad=0.5, columnspacing=1.3, handlelength=1.8,
    )

    os.makedirs(os.path.dirname(FIGURE_PNG), exist_ok=True)
    plt.savefig(FIGURE_PNG, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=SAVE_PAD)
    plt.close(fig)

    # Step (5b): the extended figure
    #────────────────────────────────────────────────────────────────────────────────────────────

    figure_height_apx = 2 * PANEL_HEIGHT + TOP_MARGIN + bottom_margin
    fig, axes = plt.subplots(
        nrows=2, ncols=3, figsize=(figure_width, figure_height_apx),
        sharex=True, sharey="row", gridspec_kw={"wspace": WSPACE, "hspace": HSPACE},
    )
    fig.subplots_adjust(
        top=1 - TOP_MARGIN / figure_height_apx,
        bottom=bottom_margin / figure_height_apx,
    )

    for column, training_regime in enumerate(training_regimes):
        render_panel(axes[0, column], training_regime, tracks)
        axes[0, column].set_title(regime_labels[training_regime], **TITLE_KWARGS)

        render_panel(axes[1, column], training_regime, ("ensemble",))

    axes[1, 1].set_xlabel(X_LABEL, fontsize=TICK_LABEL_FONTSIZE)
    axes[0, 0].set_ylabel(Y_SCORE_LABEL, fontsize=TICK_LABEL_FONTSIZE)
    axes[1, 0].set_ylabel(Y_SCORE_LABEL, fontsize=TICK_LABEL_FONTSIZE)
    axes[1, 0].text(
        -0.42, 0.5, "ensemble detail", rotation=90, transform=axes[1, 0].transAxes,
        fontsize=ROW_LABEL_FONTSIZE, style="italic", color="0.35", ha="right", va="center",
    )

    fig.legend(
        handles=legend_handles, fontsize=LEGEND_FONTSIZE, loc="center",
        bbox_to_anchor=(0.5, 0.5 * LEGEND_ROW_HEIGHT / figure_height_apx), ncol=len(legend_handles), frameon=False,
        handletextpad=0.5, columnspacing=1.3, handlelength=1.8,
    )

    os.makedirs(os.path.dirname(FIGURE_APX_PNG), exist_ok=True)
    plt.savefig(FIGURE_APX_PNG, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=SAVE_PAD)
    plt.close(fig)
