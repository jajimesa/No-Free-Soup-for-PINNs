import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors
from matplotlib.patches import Patch
import pandas as pd

from configuration import file_names as fnames
from configuration import regimes
from configuration.experiments import LOSS_TERM_DECOMPOSITION
from pipeline.experiments.best_average_vs_best_model import (
    training_regimes, regime_labels, problem_arch_pairs,
)
from pipeline.experiments.experiment_metrics import loss_term_shares, loss_term_blowup


# Routes and files definitions...

SOUPS_CSV = fnames.soups_csv(fnames.SOUPS_ROOT)
RANKING_CSV = fnames.ranking_csv(fnames.INGREDIENTS_ROOT)

DATA_CSV = fnames.results_data_csv(LOSS_TERM_DECOMPOSITION)
FIGURE_PNG = fnames.results_figure_png(LOSS_TERM_DECOMPOSITION)


# Helpers...

LOSS_TERMS = ("l_pde", "l_bc", "l_ic")

PARAMETER_SPACE_METHODS = (
    (regimes.SOUP_REGIME_NAIVE, ""),
    (regimes.SOUP_REGIME_GITREBASIN, regimes.WEIGHT_MATCHING),
    (regimes.SOUP_REGIME_GITREBASIN, regimes.ACTIVATION_MATCHING),
    (regimes.SOUP_REGIME_SIGNREBASIN, regimes.WEIGHT_MATCHING),
    (regimes.SOUP_REGIME_SIGNREBASIN, regimes.ACTIVATION_MATCHING),
)


def best_ingredient_row(training_regime, problem, arch):
    rows = ranking[
        (ranking["training_regime"] == training_regime)
        & (ranking["problem"] == problem)
        & (ranking["arch"] == arch)
        & (ranking["rank_physics"] == 1)
    ]
    if rows.empty:
        return None
    return rows.iloc[0]


def record(training_regime, problem, arch, soup_regime, matching_type, soup_type, k_sweep,
           term, value_soup, value_reference, blowup, share_soup, share_reference):
    return {
        "training_regime": training_regime,
        "problem": problem,
        "arch": arch,
        "soup_regime": soup_regime,
        "matching_type": matching_type,
        "soup_type": soup_type,
        "k_sweep": k_sweep,
        "term": term,
        "value_soup": value_soup,
        "value_reference": value_reference,
        "blowup": blowup,
        "share_soup": share_soup,
        "share_reference": share_reference,
    }


def _annotation_text_color(hex_color):
    r, g, b = matplotlib.colors.to_rgb(hex_color)
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if luminance < 0.5 else "black"


# Step (1): loading the data
#   - The soup track: soup_regime != ensemble, ranked by physics_score (the realistic,
#     deployable criterion).
#   - Ensembles carry l_pde/l_bc/l_ic as NaN (physics_score is undefined for an output
#     ensemble, see utilities/evaluation.py); excluding soup_regime == ensemble drops them.
#────────────────────────────────────────────────────────────────────────────────────────────

soups = pd.read_csv(SOUPS_CSV)
ranking = pd.read_csv(RANKING_CSV)

"""
SELECT * FROM soups
WHERE soup_regime != 'ensemble' AND ranking_criterion = 'score'
"""
soups = soups[
    (soups["soup_regime"] != regimes.SOUP_REGIME_ENSEMBLE)
    & (soups["ranking_criterion"] == regimes.RANKING_CRITERION_PHYSICS)
]


# Step (2): restricting to soft-constrained problems, and the headline figure's slice
#   - Hard-constrained problems (key ends in "_hc") carry no l_bc/l_ic term at all, so they
#     are excluded by construction: there is nothing to decompose.
#────────────────────────────────────────────────────────────────────────────────────────────

soft_constrained_pairs = []
for problem, arch in problem_arch_pairs:
    if not problem.endswith("_hc"):
        soft_constrained_pairs.append((problem, arch))

HEADLINE_SOUP_REGIME = regimes.SOUP_REGIME_NAIVE
HEADLINE_MATCHING_TYPE = ""
HEADLINE_SOUP_TYPE = regimes.SOUP_TYPE_UNIFORM
HEADLINE_K = 2


if __name__ == "__main__":

    # Step (3): sweep every (`training_regime`, `problem`, `arch`, method, `soup_type`, `k_sweep`)
    #   - `reference` is always the rank_physics == 1 ingredient, the same anchor the rest of
    #     the pipeline uses.
    #────────────────────────────────────────────────────────────────────────────────────────────

    data_rows = []

    for training_regime in training_regimes:
        for problem, arch in soft_constrained_pairs:
            reference_row = best_ingredient_row(training_regime, problem, arch)
            if reference_row is None:
                warnings.warn(
                    f"[LOSS_TERM_DECOMPOSITION] No rank_physics=1 ingredient for "
                    f"{training_regime}/{problem}/{arch} in {RANKING_CSV}; skipping."
                )
                continue

            reference_terms = (reference_row["l_pde"], reference_row["l_bc"], reference_row["l_ic"])
            reference_shares = loss_term_shares(*reference_terms)

            for soup_regime, matching_type in PARAMETER_SPACE_METHODS:
                method_rows = soups[
                    (soups["training_regime"] == training_regime)
                    & (soups["problem"] == problem)
                    & (soups["arch"] == arch)
                    & (soups["soup_regime"] == soup_regime)
                    & (soups["matching_type"].fillna("") == matching_type)
                ]

                for _, soup_row in method_rows.iterrows():
                    soup_terms = (soup_row["l_pde"], soup_row["l_bc"], soup_row["l_ic"])
                    soup_shares = loss_term_shares(*soup_terms)

                    for term, value_soup, value_reference, share_soup, share_reference in zip(
                        LOSS_TERMS, soup_terms, reference_terms, soup_shares, reference_shares,
                    ):
                        blowup = loss_term_blowup(value_soup, value_reference)
                        data_rows.append(record(
                            training_regime, problem, arch, soup_regime, matching_type,
                            soup_row["soup_type"], soup_row["k_sweep"],
                            term, value_soup, value_reference, blowup, share_soup, share_reference,
                        ))


    # Step (4): persist the CSV
    #────────────────────────────────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
    results = pd.DataFrame(data_rows)
    results.to_csv(DATA_CSV, index=False)


    # Step (4b): the headline slice (naive uniform soup, k_sweep == 2), aggregated in memory
    #────────────────────────────────────────────────────────────────────────────────────────────

    headline = results[
        (results["soup_regime"] == HEADLINE_SOUP_REGIME)
        & (results["matching_type"] == HEADLINE_MATCHING_TYPE)
        & (results["soup_type"] == HEADLINE_SOUP_TYPE)
        & (results["k_sweep"] == HEADLINE_K)
    ]

    composition_values = {}
    blowup_stats = {}
    for training_regime in training_regimes:
        regime_slice = headline[headline["training_regime"] == training_regime]

        soup_shares_by_term = {}
        reference_shares_by_term = {}
        for term in LOSS_TERMS:
            term_slice = regime_slice[regime_slice["term"] == term]
            soup_shares_by_term[term] = float(term_slice["share_soup"].median())
            reference_shares_by_term[term] = float(term_slice["share_reference"].median())

            blowup_stats[(training_regime, term)] = (
                float(term_slice["blowup"].median()),
                float(term_slice["blowup"].quantile(0.25)),
                float(term_slice["blowup"].quantile(0.75)),
            )

        composition_values[(training_regime, "ingredient")] = reference_shares_by_term
        composition_values[(training_regime, "soup")] = soup_shares_by_term


    # Step (5): loss_term_decomposition.png
    #   - Left panel: horizontal stacked bars of (s_pde, s_bc, s_ic), one row per training
    #     regime, theta_best vs the soup's theta-bar told apart by hatch (see the legend).
    #   - Right panel: grouped vertical bars of the median blow-up per term, one group per
    #     training regime, with the 25-75% range as a thin error bar.
    #────────────────────────────────────────────────────────────────────────────────────────────

    # Figure appearance...
    FONT_SANS = ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]
    MATH_FONTSET = "cm"
    AXES_LINEWIDTH = 0.8

    SEGMENT_COLOR = {"l_pde": "#17becf", "l_bc": "#bcbd22", "l_ic": "#e377c2"}
    TERM_LABEL = {"l_pde": r"$\mathcal{L}_{\mathrm{PDE}}$", "l_bc": r"$\mathcal{L}_{\mathrm{BC}}$", "l_ic": r"$\mathcal{L}_{\mathrm{IC}}$"}

    INGREDIENT_LABEL = r"$\boldsymbol{\theta}_{\mathrm{best}}$"
    SOUP_LABEL = r"$\bar{\boldsymbol{\theta}}$"
    INGREDIENT_HATCH = "///"
    THETA_LEGEND_COLOR = "0.35"         # shape/texture legend handles are grey, per house style
    ROW_LABEL_X = -0.08                 # axes-fraction: regime name, spans both bars of its row

    X_SHARE_LABEL = r"$\mathcal{L}_\mu(\boldsymbol{\theta})/\mathcal{L}(\boldsymbol{\theta})$"
    Y_BLOWUP_LABEL = r"$\log_{10}(\mathcal{L}_\mu(\bar{\boldsymbol{\theta}}) / \mathcal{L}_\mu(\boldsymbol{\theta}_{\mathrm{best}}))$"

    ANNOTATION_SHARE_THRESHOLD = 0.10   # segments narrower than this aren't annotated

    SUBBAR_HEIGHT = 0.34                # composition panel: height of each theta_best/soup sub-bar
    SUBBAR_OFFSET = 0.19                # composition panel: vertical offset from its regime's row centre
    GROUP_WIDTH = 0.7                   # blow-up panel: fraction of the regime slot
    BAR_WIDTH = GROUP_WIDTH / len(LOSS_TERMS)
    ERRORBAR_CAPSIZE = 2
    ERRORBAR_LINEWIDTH = 0.9

    PANEL_WIDTH = 2.35                  # inches, per panel
    PANEL_HEIGHT = 2.6                  # inches
    WSPACE = 0.3                        # horizontal gap between panels
                                        # the composition panel's own bars
    TOP_MARGIN = 0.35                   # inches reserved above the panels, for the titles
    TICKS_AND_XLABEL_HEIGHT = 0.45      # inches reserved right below the axes, for ticks + xlabel
    LEGEND_GAP = 0.03                   # inches between the xlabel row and the legend row
    LEGEND_ROW_HEIGHT = 0.15            # inches reserved for the legend row itself

    TICK_LABEL_FONTSIZE = 9
    X_SHARE_LABEL_FONTSIZE = 10         # bigger than TICK_LABEL_FONTSIZE: CM math renders smaller
                                        # than the sans-serif labels around it at the same size
    TITLE_FONTSIZE = 9
    ROW_LABEL_FONTSIZE = 8
    LEGEND_FONTSIZE = 9
    ANNOTATION_FONTSIZE = 6.5

    FIGURE_DPI = 300
    SAVE_PAD = 0.02                     # inches kept around the trimmed bounding box

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_SANS,
        "mathtext.fontset": MATH_FONTSET,
        "axes.linewidth": AXES_LINEWIDTH,
    })

    bottom_margin = TICKS_AND_XLABEL_HEIGHT + LEGEND_GAP + LEGEND_ROW_HEIGHT
    figure_width = 2 * PANEL_WIDTH + WSPACE
    figure_height = PANEL_HEIGHT + TOP_MARGIN + bottom_margin

    fig, (composition_ax, blowup_ax) = plt.subplots(
        nrows=1, ncols=2, figsize=(figure_width, figure_height),
        gridspec_kw={"wspace": WSPACE},
    )
    fig.subplots_adjust(
        top=1 - TOP_MARGIN / figure_height,
        bottom=bottom_margin / figure_height,
    )

    # Left panel: composition
    #────────────────────────────────────────────────────────────────────────────────────────────

    SUBBARS = (
        ("ingredient", -SUBBAR_OFFSET, INGREDIENT_HATCH, False),
        ("soup", SUBBAR_OFFSET, "", True),
    )

    y_axis_transform = composition_ax.get_yaxis_transform()

    y_positions = []
    for y, training_regime in enumerate(training_regimes):
        y_positions.append(y)
        composition_ax.text(
            ROW_LABEL_X, y, regime_labels[training_regime], transform=y_axis_transform,
            ha="right", va="center", fontsize=ROW_LABEL_FONTSIZE, clip_on=False,
        )

        for kind, offset, hatch, annotate_shares in SUBBARS:
            shares = composition_values[(training_regime, kind)]
            left = 0.0
            for term in LOSS_TERMS:
                width = shares[term]
                composition_ax.barh(
                    y + offset, width, left=left, height=SUBBAR_HEIGHT, color=SEGMENT_COLOR[term],
                    hatch=hatch, edgecolor="white", linewidth=0.4, zorder=2,
                )
                if annotate_shares and width > ANNOTATION_SHARE_THRESHOLD:
                    center = left + width / 2.0
                    composition_ax.text(
                        center, y + offset, f"{width:.2f}", ha="center", va="center",
                        fontsize=ANNOTATION_FONTSIZE, color=_annotation_text_color(SEGMENT_COLOR[term]), zorder=3,
                    )
                left += width

    composition_ax.set_yticks([])
    composition_ax.invert_yaxis()
    composition_ax.set_xlim(0.0, 1.0)
    composition_ax.set_xlabel(X_SHARE_LABEL, fontsize=X_SHARE_LABEL_FONTSIZE)
    composition_ax.set_title("loss composition", fontsize=TITLE_FONTSIZE)
    composition_ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
    for spine in ("top", "right"):
        composition_ax.spines[spine].set_visible(False)

    # Right panel: blow-up vs best ingredient...
    #────────────────────────────────────────────────────────────────────────────────────────────

    term_offset = {}
    for index, term in enumerate(LOSS_TERMS):
        term_offset[term] = (index - (len(LOSS_TERMS) - 1) / 2.0) * BAR_WIDTH

    blowup_ax.axhline(0, color="0.55", lw=0.9, zorder=1)

    x_positions = []
    for x, training_regime in enumerate(training_regimes):
        x_positions.append(x)
        for term in LOSS_TERMS:
            median, q25, q75 = blowup_stats[(training_regime, term)]
            blowup_ax.bar(
                x + term_offset[term], median, width=BAR_WIDTH, color=SEGMENT_COLOR[term],
                yerr=[[median - q25], [q75 - median]], ecolor="0.45",
                capsize=ERRORBAR_CAPSIZE, error_kw={"lw": ERRORBAR_LINEWIDTH}, zorder=2,
            )

    regime_tick_labels = []
    for training_regime in training_regimes:
        regime_tick_labels.append(regime_labels[training_regime])

    blowup_ax.set_xticks(x_positions)
    blowup_ax.set_xticklabels(regime_tick_labels, fontsize=TICK_LABEL_FONTSIZE)
    blowup_ax.set_ylabel(Y_BLOWUP_LABEL, fontsize=TICK_LABEL_FONTSIZE)
    blowup_ax.set_title("loss blow-up", fontsize=TITLE_FONTSIZE)
    blowup_ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
    for spine in ("top", "right"):
        blowup_ax.spines[spine].set_visible(False)

    # Figure-level legend...
    #────────────────────────────────────────────────────────────────────────────────────────────

    legend_handles = []
    legend_labels = []
    for term in LOSS_TERMS:
        legend_handles.append(Patch(facecolor=SEGMENT_COLOR[term], label=TERM_LABEL[term]))
        legend_labels.append(TERM_LABEL[term])
    legend_handles.append(Patch(
        facecolor=THETA_LEGEND_COLOR, edgecolor="white", hatch=INGREDIENT_HATCH, label=INGREDIENT_LABEL,
    ))
    legend_labels.append(INGREDIENT_LABEL)
    legend_handles.append(Patch(facecolor=THETA_LEGEND_COLOR, label=SOUP_LABEL))
    legend_labels.append(SOUP_LABEL)
    fig.legend(
        legend_handles, legend_labels, fontsize=LEGEND_FONTSIZE, loc="center",
        bbox_to_anchor=(0.5, 0.5 * LEGEND_ROW_HEIGHT / figure_height), ncol=len(legend_handles), frameon=False,
        handletextpad=0.5, columnspacing=1.3, handlelength=1.8,
    )

    # Saving figure...
    os.makedirs(os.path.dirname(FIGURE_PNG), exist_ok=True)
    plt.savefig(FIGURE_PNG, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=SAVE_PAD)
    plt.close(fig)
