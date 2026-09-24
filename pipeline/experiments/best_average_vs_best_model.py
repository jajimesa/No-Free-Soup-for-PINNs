import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors
import matplotlib.ticker
import numpy as np
import pandas as pd

from configuration import file_names as fnames
from configuration import regimes
from configuration.architectures import PROBLEM_ARCHS, ARCH_SIZES
from configuration.experiments import (
    BEST_AVERAGE_VS_BEST_MODEL, BEST_AVERAGE_VS_BEST_MODEL_SUMMARY,
    BEST_AVERAGE_VS_BEST_MODEL_SUMMARY_BY_CONSTRAINT, BEST_AVERAGE_VS_BEST_MODEL_SUMMARY_BY_LINEARITY,
    BEST_AVERAGE_VS_BEST_MODEL_SUMMARY_BY_WIDTH, BEST_AVERAGE_VS_BEST_MODEL_SUMMARY_COMBINED,
    BEST_AVERAGE_VS_BEST_MODEL_IMPROVEMENTS,
)
from pipeline.experiments.experiment_metrics import log10_error_ratio


# Routes and files definitions...

SOUPS_CSV = fnames.soups_csv(fnames.SOUPS_ROOT)
RANKING_CSV = fnames.ranking_csv(fnames.INGREDIENTS_ROOT)
GREEDY_HISTORY_CSV = fnames.greedy_history_csv(fnames.SOUPS_ROOT)

DATA_CSV = fnames.results_data_csv(BEST_AVERAGE_VS_BEST_MODEL)
FIGURE_PNG = fnames.results_figure_png(BEST_AVERAGE_VS_BEST_MODEL)


# Helpers...

def best_individual_l2_error(training_regime, problem, arch):
    rows = ranking[
        (ranking["training_regime"] == training_regime)
        & (ranking["problem"] == problem)
        & (ranking["arch"] == arch)
        & (ranking["rank_physics"] == 1)
    ]
    if rows.empty:
        return None
    return rows.iloc[0]["l2_relative_error"]


def best_soup_row(training_regime, problem, arch):
    candidates = soups[
        (soups["training_regime"] == training_regime)
        & (soups["problem"] == problem)
        & (soups["arch"] == arch)
        & (soups["soup_regime"] != regimes.SOUP_REGIME_ENSEMBLE)
        & (soups["ranking_criterion"] == regimes.RANKING_CRITERION_PHYSICS)
    ]
    if candidates.empty:
        return None
    return candidates.loc[candidates["l2_relative_error"].idxmin()]


def best_ensemble_row(training_regime, problem, arch):
    candidates = soups[
        (soups["training_regime"] == training_regime)
        & (soups["problem"] == problem)
        & (soups["arch"] == arch)
        & (soups["soup_regime"] == regimes.SOUP_REGIME_ENSEMBLE)
        & (soups["ranking_criterion"] == regimes.RANKING_CRITERION_L2)
    ]
    if candidates.empty:
        return None
    return candidates.loc[candidates["l2_relative_error"].idxmin()]


def y_score(winner_row, best_individual_l2_error):
    if winner_row is None or best_individual_l2_error is None:
        return float("nan")
    return log10_error_ratio(winner_row["l2_relative_error"], best_individual_l2_error)


def record(problem, arch, training_regime, rectangle, y, winner_row, best_individual_l2_error):
    if winner_row is None:
        winner_soup_regime, winner_matching_type, winner_soup_type = "", "", ""
        winner_k_sweep, winner_seeds, l2_winner = "", "", float("nan")
    else:
        winner_soup_regime = winner_row["soup_regime"]
        winner_matching_type = winner_row["matching_type"]
        winner_soup_type = winner_row["soup_type"]
        winner_k_sweep = winner_row["k_sweep"]
        winner_seeds = winner_row["seeds"]
        l2_winner = winner_row["l2_relative_error"]
    return {
        "problem": problem,
        "arch": arch,
        "training_regime": training_regime,
        "rectangle": rectangle,
        "y": y,
        "l2_best_individual": best_individual_l2_error,
        "l2_winner": l2_winner,
        "winner_soup_regime": winner_soup_regime,
        "winner_matching_type": winner_matching_type,
        "winner_soup_type": winner_soup_type,
        "winner_k_sweep": winner_k_sweep,
        "winner_seeds": winner_seeds,
    }


def build_grouping_grids(row_order, group_of, member_id, group_column, count_column, member_column):
    """
    Aggregates y(u) over every (problem, arch) pair that `group_of` maps onto each label in
    `row_order`; mirrors the historic per-problem summary (mean/std over the valid members, NaNs
    excluded) for an arbitrary grouping. Returns the CSV rows plus the four mean/std grids.
    """
    data_rows = []
    soup_mean_grid, soup_std_grid = [], []
    ensemble_mean_grid, ensemble_std_grid = [], []

    for group_label in row_order:
        members = []
        for pair, label in group_of.items():
            if label == group_label:
                members.append(pair)

        soup_mean_row, soup_std_row = [], []
        ensemble_mean_row, ensemble_std_row = [], []

        for training_regime in training_regimes:
            soup_ys, ensemble_ys = [], []

            for problem, arch in members:
                best_individual_l2 = best_individual_l2_error(training_regime, problem, arch)

                soup_row = best_soup_row(training_regime, problem, arch)
                soup_ys.append(y_score(soup_row, best_individual_l2))

                ensemble_row = best_ensemble_row(training_regime, problem, arch)
                ensemble_ys.append(y_score(ensemble_row, best_individual_l2))

            soup_valid = []
            for y in soup_ys:
                if not pd.isna(y):
                    soup_valid.append(y)
            ensemble_valid = []
            for y in ensemble_ys:
                if not pd.isna(y):
                    ensemble_valid.append(y)

            soup_mean = float(np.mean(soup_valid)) if soup_valid else float("nan")
            soup_std = float(np.std(soup_valid)) if soup_valid else float("nan")
            ensemble_mean = float(np.mean(ensemble_valid)) if ensemble_valid else float("nan")
            ensemble_std = float(np.std(ensemble_valid)) if ensemble_valid else float("nan")

            soup_members_text = []
            for (problem, arch), y in zip(members, soup_ys):
                soup_members_text.append(f"{member_id(problem, arch)}={y:.4f}")
            ensemble_members_text = []
            for (problem, arch), y in zip(members, ensemble_ys):
                ensemble_members_text.append(f"{member_id(problem, arch)}={y:.4f}")

            data_rows.append({
                group_column: group_label, "training_regime": training_regime, "rectangle": "soup",
                "y_mean": soup_mean, "y_std": soup_std, count_column: len(soup_valid),
                member_column: ";".join(soup_members_text),
            })
            data_rows.append({
                group_column: group_label, "training_regime": training_regime, "rectangle": "ensemble",
                "y_mean": ensemble_mean, "y_std": ensemble_std, count_column: len(ensemble_valid),
                member_column: ";".join(ensemble_members_text),
            })

            soup_mean_row.append(soup_mean)
            soup_std_row.append(soup_std)
            ensemble_mean_row.append(ensemble_mean)
            ensemble_std_row.append(ensemble_std)

        soup_mean_grid.append(soup_mean_row)
        soup_std_grid.append(soup_std_row)
        ensemble_mean_grid.append(ensemble_mean_row)
        ensemble_std_grid.append(ensemble_std_row)

    return data_rows, soup_mean_grid, soup_std_grid, ensemble_mean_grid, ensemble_std_grid


def value_annotation_fn(soup_grid, ensemble_grid):
    def annotate(rectangle, row_index, column_index):
        grid = soup_grid if rectangle == "soup" else ensemble_grid
        y = grid[row_index][column_index]
        if pd.isna(y):
            return None
        return f"{y:.2f}"
    return annotate


def fine_value_annotation_fn(soup_grid, ensemble_grid):
    """
    As `value_annotation_fn`, two decimals, but with as many as it takes for the values below a
    hundredth of a decade not to read as 0.00.
    """
    def annotate(rectangle, row_index, column_index):
        grid = soup_grid if rectangle == "soup" else ensemble_grid
        y = grid[row_index][column_index]
        if pd.isna(y):
            return None
        if abs(y) >= 1e-2:
            return f"{y:.2f}"
        if abs(y) >= 1e-3:
            return f"{y:.3f}"
        return f"{y:.4f}"
    return annotate


def mean_std_annotation_fn(soup_mean_grid, soup_std_grid, ensemble_mean_grid, ensemble_std_grid):
    def annotate(rectangle, row_index, column_index):
        if rectangle == "soup":
            mean_grid, std_grid = soup_mean_grid, soup_std_grid
        else:
            mean_grid, std_grid = ensemble_mean_grid, ensemble_std_grid
        mean = mean_grid[row_index][column_index]
        std = std_grid[row_index][column_index]
        if pd.isna(mean):
            return None
        if pd.isna(std):
            return f"{mean:.2f}"
        return f"{mean:.2f}\n±{std:.2f}"
    return annotate


# Figure appearance, shared by every heatmap figure in this file (single-block or stacked)...
FONT_SANS = ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]
MATH_FONTSET = "cm"
AXES_LINEWIDTH = 0.8

Y_SCORE_LABEL = r"$y(u) = \log_{10}(e_{L^2}(u) / e_{L^2}(u_{\mathrm{best}}))$"

COLORMAP = "RdBu_r"
NAN_COLOR = "lightgray"
CELL_ASPECT = "auto"
NEG_LEVEL_COUNT = 5                # target number of color bins on the improvement (blue) side
POS_LEVEL_COUNT = 9                # target number of color bins on the degradation (red) side
BLUE_SPAN = 0.55                   # blue bins are compressed into this fraction of the blue half

GRID_COLOR = "white"
GRID_LINEWIDTH = 0.5

BLOCK_WIDTH = 1.7                  # figure width budget per rectangle, in inches
COLUMN_SEP = 0.10                  # horizontal gap between the two rectangles (wspace)
TOP_MARGIN = 0.35                  # inches reserved above the rectangles, for the titles
BOTTOM_MARGIN = 0.75               # inches reserved below the rectangles, for the colorbar
COLORBAR_BOTTOM = 0.30             # inches from the figure bottom to the colorbar
COLORBAR_HEIGHT = 0.13             # colorbar thickness, in inches
BLOCK_GAP = 0.35                   # inches of vertical gap between stacked blocks

VERTICAL_COLORBAR = True           # True: colorbar right of the rectangles; False: below them
COLORBAR_LEFT = 0.18               # inches from the rectangles' right edge to the colorbar
COLORBAR_WIDTH = 0.13              # colorbar thickness when vertical, in inches
COLORBAR_RIGHT_MARGIN = 0.80       # inches reserved right of the colorbar, for ticks and label
VERTICAL_BOTTOM_MARGIN = 0.30      # inches below the rectangles when the colorbar isn't there

ANNOTATION_LIGHT_COLOR = "white"
ANNOTATION_DARK_COLOR = "black"

ROW_LABEL_FONTSIZE = 8
Y_SCORE_LABEL_FONTSIZE = 10         # bigger than ROW_LABEL_FONTSIZE: CM math renders smaller
                                    # than the sans-serif labels around it at the same size
TITLE_FONTSIZE = 9
TITLE_PAD = 5

FIGURE_DPI = 300
SAVE_PAD = 0.02                    # inches kept around the trimmed bounding box


def compute_color_scale(grids):
    """
    Discrete color levels (improvements and degradations scaled separately, since they're on
    very different magnitudes), plus the colormap/norm built from them. Pooling every grid
    passed in gives them one shared scale, whether that's the two rectangles of one figure or
    every block of a stacked figure.
    """
    all_y = []
    for grid in grids:
        for grid_row in grid:
            for y in grid_row:
                if not pd.isna(y):
                    all_y.append(y)

    data_min = 0.0
    data_max = 0.0
    for y in all_y:
        if y < data_min:
            data_min = y
        if y > data_max:
            data_max = y

    levels = [0.0]
    if data_min < 0.0:
        negative_ticks = matplotlib.ticker.MaxNLocator(nbins=NEG_LEVEL_COUNT).tick_values(data_min, 0.0)
        negative_levels = []
        for tick in sorted(negative_ticks):
            if tick < 0.0:
                negative_levels.append(tick)
        if not negative_levels:
            negative_levels = [data_min]
        negative_levels[0] = min(negative_levels[0], data_min)
        levels = negative_levels + levels
    if data_max > 0.0:
        positive_ticks = matplotlib.ticker.MaxNLocator(nbins=POS_LEVEL_COUNT).tick_values(0.0, data_max)
        positive_levels = []
        for tick in sorted(positive_ticks):
            if tick > 0.0:
                positive_levels.append(tick)
        if not positive_levels:
            positive_levels = [data_max]
        positive_levels[-1] = max(positive_levels[-1], data_max)
        levels = levels + positive_levels
    if len(levels) < 2:
        levels = [-1.0, 0.0, 1.0]

    base_cmap = plt.get_cmap(COLORMAP)
    bin_colors = []
    for lower, upper in zip(levels[:-1], levels[1:]):
        midpoint = 0.5 * (lower + upper)
        if midpoint < 0.0:
            position = 0.5 - 0.5 * BLUE_SPAN * (midpoint / levels[0])
        elif midpoint > 0.0:
            position = 0.5 + 0.5 * (midpoint / levels[-1])
        else:
            position = 0.5
        bin_colors.append(base_cmap(position))
    cmap = matplotlib.colors.ListedColormap(bin_colors)
    cmap.set_bad(NAN_COLOR)
    norm = matplotlib.colors.BoundaryNorm(levels, cmap.N, clip=True)
    return levels, cmap, norm


def render_heatmap_figure(row_labels, column_labels, soup_grid, ensemble_grid, annotate,
                           figure_png, label_column_width, row_height, annotation_fontsize):
    """
    Renders the two-rectangle ("Best soup" / "Best ensemble") discrete heatmap shared by the
    macro figure and every summary grouping. `annotate(rectangle, row_index, column_index)`
    returns the cell text (None leaves it blank); colour always follows `soup_grid`/`ensemble_grid`.
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_SANS,
        "mathtext.fontset": MATH_FONTSET,
        "axes.linewidth": AXES_LINEWIDTH,
    })

    levels, cmap, norm = compute_color_scale((soup_grid, ensemble_grid))

    # Creating the figure: one axis per rectangle, sharing the color scale...
    n_rows = len(row_labels)
    if VERTICAL_COLORBAR:
        right_margin = COLORBAR_LEFT + COLORBAR_WIDTH + COLORBAR_RIGHT_MARGIN
        bottom_margin = VERTICAL_BOTTOM_MARGIN
        figure_width = label_column_width + 2 * BLOCK_WIDTH + right_margin
    else:
        right_margin = 0.04
        bottom_margin = BOTTOM_MARGIN
        figure_width = label_column_width + 2 * BLOCK_WIDTH
    figure_height = row_height * n_rows + TOP_MARGIN + bottom_margin
    fig, (soup_ax, ensemble_ax) = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(figure_width, figure_height),
        gridspec_kw={"wspace": COLUMN_SEP},
    )
    fig.subplots_adjust(
        left=label_column_width / figure_width,
        right=1 - right_margin / figure_width,
        top=1 - TOP_MARGIN / figure_height,
        bottom=bottom_margin / figure_height,
    )

    soup_image = soup_ax.imshow(soup_grid, cmap=cmap, norm=norm, aspect=CELL_ASPECT)
    ensemble_image = ensemble_ax.imshow(ensemble_grid, cmap=cmap, norm=norm, aspect=CELL_ASPECT)

    # Gridlines sit on minor ticks placed at the cell edges...
    minor_x_ticks = []
    for x in range(len(column_labels) + 1):
        minor_x_ticks.append(x - 0.5)
    minor_y_ticks = []
    for y in range(n_rows + 1):
        minor_y_ticks.append(y - 0.5)

    # Annotating each cell with the text the caller decided on...
    for rectangle, ax, grid, title in (
        ("soup", soup_ax, soup_grid, "Best soup"),
        ("ensemble", ensemble_ax, ensemble_grid, "Best ensemble"),
    ):
        ax.set_title(title, fontsize=TITLE_FONTSIZE, pad=TITLE_PAD)
        ax.set_xticks(range(len(column_labels)))
        ax.set_xticklabels(column_labels, fontsize=ROW_LABEL_FONTSIZE)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_linewidth(AXES_LINEWIDTH)

        ax.set_xticks(minor_x_ticks, minor=True)
        ax.set_yticks(minor_y_ticks, minor=True)
        ax.grid(which="minor", color=GRID_COLOR, linewidth=GRID_LINEWIDTH)
        ax.tick_params(which="minor", length=0)

        for row_index, grid_row in enumerate(grid):
            for column_index, y in enumerate(grid_row):
                if pd.isna(y):
                    continue
                text = annotate(rectangle, row_index, column_index)
                if text is None:
                    continue
                # Text color follows the cell's own luminance, for readability...
                cell_r, cell_g, cell_b, _ = cmap(norm(y))
                luminance = 0.299 * cell_r + 0.587 * cell_g + 0.114 * cell_b
                text_color = ANNOTATION_LIGHT_COLOR if luminance < 0.5 else ANNOTATION_DARK_COLOR
                ax.text(column_index, row_index, text, ha="center", va="center",
                        fontsize=annotation_fontsize, color=text_color)

    # Row labels only go on the left axis; the right one shares the same rows...
    soup_ax.set_yticks(range(n_rows))
    soup_ax.set_yticklabels(row_labels, fontsize=ROW_LABEL_FONTSIZE)
    ensemble_ax.set_yticks([])

    # One shared colorbar for both rectangles, spanning their combined width (or their height)...
    soup_position, ensemble_position = soup_ax.get_position(), ensemble_ax.get_position()
    if VERTICAL_COLORBAR:
        colorbar_orientation = "vertical"
        colorbar_ax = fig.add_axes([
            ensemble_position.x1 + COLORBAR_LEFT / figure_width,
            soup_position.y0,
            COLORBAR_WIDTH / figure_width,
            soup_position.y1 - soup_position.y0,
        ])
    else:
        colorbar_orientation = "horizontal"
        colorbar_ax = fig.add_axes([
            soup_position.x0,
            COLORBAR_BOTTOM / figure_height,
            ensemble_position.x1 - soup_position.x0,
            COLORBAR_HEIGHT / figure_height,
        ])

    # Only whole-number ticks, otherwise the labels crowd together.
    colorbar_ticks = []
    for tick in range(math.ceil(levels[0]), math.floor(levels[-1]) + 1):
        colorbar_ticks.append(tick)
    if not colorbar_ticks:
        colorbar_ticks = None

    colorbar = fig.colorbar(ensemble_image, cax=colorbar_ax, orientation=colorbar_orientation,
                            spacing="proportional", ticks=colorbar_ticks)
    colorbar.set_label(Y_SCORE_LABEL, fontsize=Y_SCORE_LABEL_FONTSIZE)
    colorbar.ax.tick_params(labelsize=ROW_LABEL_FONTSIZE, length=2)
    colorbar.outline.set_linewidth(AXES_LINEWIDTH)

    # Saving figure...
    os.makedirs(os.path.dirname(figure_png), exist_ok=True)
    plt.savefig(figure_png, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=SAVE_PAD)
    plt.close(fig)


def render_stacked_heatmap_figure(blocks, column_labels, figure_png,
                                   label_column_width, row_height, annotation_fontsize):
    """
    Stacks several groupings into a single figure: one "Best soup" / "Best ensemble" 
    pair of axes per block, one on top of the other with a gap in between, all
    sharing one discrete color scale and one colorbar plotted once at the bottom.
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_SANS,
        "mathtext.fontset": MATH_FONTSET,
        "axes.linewidth": AXES_LINEWIDTH,
    })

    all_grids = []
    for block in blocks:
        all_grids.append(block["soup_grid"])
        all_grids.append(block["ensemble_grid"])
    levels, cmap, norm = compute_color_scale(all_grids)

    n_rows_total = 0
    for block in blocks:
        n_rows_total += len(block["row_labels"])
    n_gaps = len(blocks) - 1

    if VERTICAL_COLORBAR:
        right_margin = COLORBAR_LEFT + COLORBAR_WIDTH + COLORBAR_RIGHT_MARGIN
        bottom_margin = VERTICAL_BOTTOM_MARGIN
        figure_width = label_column_width + 2 * BLOCK_WIDTH + right_margin
    else:
        bottom_margin = BOTTOM_MARGIN
        figure_width = label_column_width + 2 * BLOCK_WIDTH
    figure_height = row_height * n_rows_total + BLOCK_GAP * n_gaps + TOP_MARGIN + bottom_margin

    fig = plt.figure(figsize=(figure_width, figure_height))

    column_gap = COLUMN_SEP * BLOCK_WIDTH
    soup_x0 = label_column_width
    ensemble_x0 = label_column_width + BLOCK_WIDTH + column_gap

    minor_x_ticks = []
    for x in range(len(column_labels) + 1):
        minor_x_ticks.append(x - 0.5)

    # Laying out one pair of axes per block, stacked top to bottom with BLOCK_GAP in between...
    block_axes = []
    blocks_top = figure_height - TOP_MARGIN
    blocks_bottom = blocks_top
    top_cursor = blocks_top
    for block in blocks:
        block_height = row_height * len(block["row_labels"])
        y0 = top_cursor - block_height

        soup_ax = fig.add_axes([soup_x0 / figure_width, y0 / figure_height,
                                 BLOCK_WIDTH / figure_width, block_height / figure_height])
        ensemble_ax = fig.add_axes([ensemble_x0 / figure_width, y0 / figure_height,
                                     BLOCK_WIDTH / figure_width, block_height / figure_height])
        block_axes.append((block, soup_ax, ensemble_ax))

        blocks_bottom = y0
        top_cursor = y0 - BLOCK_GAP

    # Column titles sit only above the top-most block; every other block shares their meaning...
    _, top_soup_ax, top_ensemble_ax = block_axes[0]
    top_soup_ax.set_title("Best soup", fontsize=TITLE_FONTSIZE, pad=TITLE_PAD)
    top_ensemble_ax.set_title("Best ensemble", fontsize=TITLE_FONTSIZE, pad=TITLE_PAD)

    last_image = None
    for block, soup_ax, ensemble_ax in block_axes:
        row_labels = block["row_labels"]
        annotate = block["annotate"]
        n_rows = len(row_labels)

        soup_ax.imshow(block["soup_grid"], cmap=cmap, norm=norm, aspect=CELL_ASPECT)
        last_image = ensemble_ax.imshow(block["ensemble_grid"], cmap=cmap, norm=norm, aspect=CELL_ASPECT)

        minor_y_ticks = []
        for y in range(n_rows + 1):
            minor_y_ticks.append(y - 0.5)

        for rectangle, ax, grid in (
            ("soup", soup_ax, block["soup_grid"]),
            ("ensemble", ensemble_ax, block["ensemble_grid"]),
        ):
            ax.set_xticks(range(len(column_labels)))
            ax.set_xticklabels(column_labels, fontsize=ROW_LABEL_FONTSIZE)
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_linewidth(AXES_LINEWIDTH)

            ax.set_xticks(minor_x_ticks, minor=True)
            ax.set_yticks(minor_y_ticks, minor=True)
            ax.grid(which="minor", color=GRID_COLOR, linewidth=GRID_LINEWIDTH)
            ax.tick_params(which="minor", length=0)

            for row_index, grid_row in enumerate(grid):
                for column_index, y in enumerate(grid_row):
                    if pd.isna(y):
                        continue
                    text = annotate(rectangle, row_index, column_index)
                    if text is None:
                        continue
                    cell_r, cell_g, cell_b, _ = cmap(norm(y))
                    luminance = 0.299 * cell_r + 0.587 * cell_g + 0.114 * cell_b
                    text_color = ANNOTATION_LIGHT_COLOR if luminance < 0.5 else ANNOTATION_DARK_COLOR
                    ax.text(column_index, row_index, text, ha="center", va="center",
                            fontsize=annotation_fontsize, color=text_color)

        soup_ax.set_yticks(range(n_rows))
        soup_ax.set_yticklabels(row_labels, fontsize=ROW_LABEL_FONTSIZE)
        ensemble_ax.set_yticks([])

    # One shared colorbar, plotted once: right of every block, or below every block...
    if VERTICAL_COLORBAR:
        colorbar_orientation = "vertical"
        colorbar_ax = fig.add_axes([
            (ensemble_x0 + BLOCK_WIDTH + COLORBAR_LEFT) / figure_width,
            blocks_bottom / figure_height,
            COLORBAR_WIDTH / figure_width,
            (blocks_top - blocks_bottom) / figure_height,
        ])
    else:
        colorbar_orientation = "horizontal"
        colorbar_ax = fig.add_axes([
            soup_x0 / figure_width,
            COLORBAR_BOTTOM / figure_height,
            (ensemble_x0 + BLOCK_WIDTH - soup_x0) / figure_width,
            COLORBAR_HEIGHT / figure_height,
        ])

    colorbar_ticks = []
    for tick in range(math.ceil(levels[0]), math.floor(levels[-1]) + 1):
        colorbar_ticks.append(tick)
    if not colorbar_ticks:
        colorbar_ticks = None

    colorbar = fig.colorbar(last_image, cax=colorbar_ax, orientation=colorbar_orientation,
                            spacing="proportional", ticks=colorbar_ticks)
    colorbar.set_label(Y_SCORE_LABEL, fontsize=Y_SCORE_LABEL_FONTSIZE)
    colorbar.ax.tick_params(labelsize=ROW_LABEL_FONTSIZE, length=2)
    colorbar.outline.set_linewidth(AXES_LINEWIDTH)

    os.makedirs(os.path.dirname(figure_png), exist_ok=True)
    plt.savefig(figure_png, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=SAVE_PAD)
    plt.close(fig)


# Step (1): loading the data
#   - Both soups and ensembles must have more than one ingredient (if not, it's pointless)
#────────────────────────────────────────────────────────────────────────────────────────────

soups = pd.read_csv(SOUPS_CSV)
ranking = pd.read_csv(RANKING_CSV)
greedy_history = pd.read_csv(GREEDY_HISTORY_CSV)

# A uniform soup/ensemble with a single ingredient is just one seed, not a real average.
"""
SELECT * FROM soups
WHERE soup_type = 'uniform' AND k_sweep > 1
"""
uniform_soups = soups[(soups["soup_type"] == regimes.SOUP_TYPE_UNIFORM) & (soups["k_sweep"] > 1)]

# A greedy soup/ensemble must have accepted more than one ingredient.
"""
SELECT soups.* FROM soups JOIN greedy_history ON
    soups.training_regime   = greedy_history.training_regime AND
    soups.soup_regime       = greedy_history.soup_regime AND
    soups.matching_type   = greedy_history.matching_type AND
    soups.problem           = greedy_history.problem AND
    soups.arch              = greedy_history.arch AND
    soups.ranking_criterion = greedy_history.ranking_criterion AND
    soups.k_sweep           = greedy_history.k_sweep AND
WHERE soups.soup_type = 'greedy' AND greedy_history.num_accepted > 1
"""
greedy_join_columns = [
    "training_regime", "soup_regime", "matching_type",
    "problem", "arch", "ranking_criterion", "k_sweep",
]
greedy_soups = soups[soups["soup_type"] == regimes.SOUP_TYPE_GREEDY]
greedy_soups = greedy_soups.merge(
    greedy_history[greedy_join_columns + ["num_accepted"]],
    on=greedy_join_columns, how="inner",
)
greedy_soups = greedy_soups[greedy_soups
                            ["num_accepted"] > 1]
greedy_soups = greedy_soups.drop(columns=["num_accepted"])

soups = pd.concat([uniform_soups, greedy_soups], ignore_index=True)


# Step (2): creating the rows (`problem`, `arch`) and the columns (`training_regime`)
#────────────────────────────────────────────────────────────────────────────────────────────

PROBLEM_ORDER = (
    "convection", "convection_hc",
    "heat", "heat_hc",
    "helmholtz", "helmholtz_hc",
    "allen_cahn", "allen_cahn_hc",
    "burgers", "burgers_hc",
    "schrodinger", "schrodinger_hc",
)

# PROBLEM_ARCHS declares 4 archs per family (up to the "overparametrised" one) but only 3 are
# actually trained; keep only the pairs that appear in ranking.csv, so the macro figure doesn't
# carry empty rows.
_present_pairs = set(zip(ranking["problem"], ranking["arch"]))

problem_arch_pairs = []
for problem in PROBLEM_ORDER:
    for arch in PROBLEM_ARCHS[problem]:
        if (problem, arch) in _present_pairs:
            problem_arch_pairs.append((problem, arch))

training_regimes = regimes.TRAINING_REGIME_ORDER  # (independent, early, late)
regime_labels = {
    regimes.TRAINING_REGIME_INDEPENDENT: "indep.",
    regimes.TRAINING_REGIME_EARLY: "early",
    regimes.TRAINING_REGIME_LATE: "late",
}


# Step (2b): the summary groupings ("problem", "constraint", "linearity", "width")
#────────────────────────────────────────────────────────────────────────────────────────────

LINEAR_PROBLEMS = {"convection", "heat", "helmholtz"}
NONLINEAR_PROBLEMS = {"burgers", "allen_cahn", "schrodinger"}

def _constraint_of(problem):
    if problem.endswith("_hc"):
        return "hard-constrained"
    return "soft-constrained"

def _linearity_of(problem):
    base = problem[:-3] if problem.endswith("_hc") else problem
    if base in LINEAR_PROBLEMS:
        return "linear"
    return "nonlinear"

def _width_of(problem, arch):
    family = PROBLEM_ARCHS[problem]
    return ARCH_SIZES[family.index(arch)]

_all_problem_arch_pairs = []
for problem, archs in PROBLEM_ARCHS.items():
    for arch in archs:
        _all_problem_arch_pairs.append((problem, arch))

_group_of_problem, _group_of_constraint, _group_of_linearity, _group_of_width = {}, {}, {}, {}
for problem, arch in _all_problem_arch_pairs:
    _group_of_problem[(problem, arch)] = problem
    _group_of_constraint[(problem, arch)] = _constraint_of(problem)
    _group_of_linearity[(problem, arch)] = _linearity_of(problem)
    _group_of_width[(problem, arch)] = _width_of(problem, arch)

# Drop "overparametrised"
_trained_widths = set()
for problem, arch in problem_arch_pairs:
    _trained_widths.add(_width_of(problem, arch))
_width_row_order = []
for size in ARCH_SIZES:
    if size in _trained_widths:
        _width_row_order.append(size)

GROUPINGS = {
    "problem": {
        "row_order": list(PROBLEM_ORDER),
        "group_of": _group_of_problem,
        "member_id": lambda problem, arch: arch,
        "group_column": "problem", "count_column": "n_archs", "member_column": "y_per_arch",
        "experiment_name": BEST_AVERAGE_VS_BEST_MODEL_SUMMARY,
    },
    "constraint": {
        "row_order": ("soft-constrained", "hard-constrained"),
        "group_of": _group_of_constraint,
        "member_id": lambda problem, arch: f"{problem}/{arch}",
        "group_column": "group", "count_column": "n_members", "member_column": "y_per_member",
        "experiment_name": BEST_AVERAGE_VS_BEST_MODEL_SUMMARY_BY_CONSTRAINT,
    },
    "linearity": {
        "row_order": ("linear", "nonlinear"),
        "group_of": _group_of_linearity,
        "member_id": lambda problem, arch: f"{problem}/{arch}",
        "group_column": "group", "count_column": "n_members", "member_column": "y_per_member",
        "experiment_name": BEST_AVERAGE_VS_BEST_MODEL_SUMMARY_BY_LINEARITY,
    },
    "width": {
        "row_order": _width_row_order,
        "group_of": _group_of_width,
        "member_id": lambda problem, arch: f"{problem}/{arch}",
        "group_column": "group", "count_column": "n_members", "member_column": "y_per_member",
        "experiment_name": BEST_AVERAGE_VS_BEST_MODEL_SUMMARY_BY_WIDTH,
    },
}

SUMMARY_GROUPINGS_TO_RENDER = ("problem", "constraint", "linearity", "width")


if __name__ == "__main__":

    # Step (3): sweep every (`problem`, `arch`, `training_regime`), for the macro figure
    #   - Lookups for the best individual model, the best soup, and the best ensemble.
    #   - Best individual model and best soup are both selected by `physics_score`
    #     (realistic, deployable criterion).
    #   - Best ensemble is selected by `l2_relative_error` (oracle).
    #────────────────────────────────────────────────────────────────────────────────────────────

    data_rows = []
    soup_grid = []
    ensemble_grid = []

    for problem, arch in problem_arch_pairs:
        soup_grid_row = []
        ensemble_grid_row = []

        for training_regime in training_regimes:
            best_individual_l2 = best_individual_l2_error(training_regime, problem, arch)

            soup_row = best_soup_row(training_regime, problem, arch)
            y_soup = y_score(soup_row, best_individual_l2)
            data_rows.append(record(problem, arch, training_regime, "soup", y_soup, soup_row, best_individual_l2))
            soup_grid_row.append(y_soup)

            ensemble_row = best_ensemble_row(training_regime, problem, arch)
            y_ensemble = y_score(ensemble_row, best_individual_l2)
            data_rows.append(record(problem, arch, training_regime, "ensemble", y_ensemble, ensemble_row, best_individual_l2))
            ensemble_grid_row.append(y_ensemble)

        soup_grid.append(soup_grid_row)
        ensemble_grid.append(ensemble_grid_row)


    # Step (4a): persist the macro CSV
    #   - Records who won each cell; the figure won't.
    #────────────────────────────────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
    results = pd.DataFrame(data_rows)
    results.to_csv(DATA_CSV, index=False)


    # Step (3b) / (4b): sweep and persist every requested summary grouping
    #────────────────────────────────────────────────────────────────────────────────────────────

    grouping_grids = {}
    for grouping_name in SUMMARY_GROUPINGS_TO_RENDER:
        spec = GROUPINGS[grouping_name]
        grouping_rows, soup_mean_grid, soup_std_grid, ensemble_mean_grid, ensemble_std_grid = build_grouping_grids(
            spec["row_order"], spec["group_of"], spec["member_id"],
            spec["group_column"], spec["count_column"], spec["member_column"],
        )
        grouping_grids[grouping_name] = (soup_mean_grid, soup_std_grid, ensemble_mean_grid, ensemble_std_grid)

        grouping_data_csv = fnames.results_data_csv(spec["experiment_name"])
        os.makedirs(os.path.dirname(grouping_data_csv), exist_ok=True)
        pd.DataFrame(grouping_rows).to_csv(grouping_data_csv, index=False)


    # Step (5): the two-rectangle heatmap figures
    #   - Two columns for "Best soup" and "Best ensemble", shared by every figure below.
    #   - (5a) is the macro figure, rows in the form of "Problem" and "Architecture".
    #   - (5b) is one figure per requested summary grouping, one row per group label.
    #────────────────────────────────────────────────────────────────────────────────────────────

    column_labels = []
    for training_regime in training_regimes:
        column_labels.append(regime_labels[training_regime])

    # Step (5a): the macro figure.
    #────────────────────────────────────────────────────────────────────────────────────────────

    LABEL_COLUMN_WIDTH = 1.7           # figure width budget for row labels, in inches
    ROW_HEIGHT = 0.24                  # figure height per row, in inches
    ANNOTATION_FONTSIZE = 7

    row_labels = []
    for problem, arch in problem_arch_pairs:
        row_labels.append(f"{problem} / {arch}")

    render_heatmap_figure(
        row_labels, column_labels, soup_grid, ensemble_grid,
        value_annotation_fn(soup_grid, ensemble_grid),
        FIGURE_PNG, LABEL_COLUMN_WIDTH, ROW_HEIGHT, ANNOTATION_FONTSIZE,
    )

    # Step (5a'): the macro figure restricted to its rows (problem, arch) with at least one best
    #             soup improving on the best individual model (y < 0); every cell of those rows is
    #             kept, degradations included, and the cells are persisted to their own CSV.
    #────────────────────────────────────────────────────────────────────────────────────────────

    improving_rows = []
    for row_index, soup_grid_row in enumerate(soup_grid):
        if any(not pd.isna(y) and y < 0 for y in soup_grid_row):
            improving_rows.append(row_index)

    improving_records = []
    for row_index in improving_rows:
        problem, arch = problem_arch_pairs[row_index]
        for column_index, training_regime in enumerate(training_regimes):
            y_soup = soup_grid[row_index][column_index]
            improving_records.append({
                "problem": problem, "arch": arch, "training_regime": training_regime,
                "y_soup": y_soup, "y_ensemble": ensemble_grid[row_index][column_index],
                "soup_improves": bool(y_soup < 0),
            })
    improvements_data_csv = fnames.results_data_csv(BEST_AVERAGE_VS_BEST_MODEL_IMPROVEMENTS)
    pd.DataFrame(improving_records).to_csv(improvements_data_csv, index=False)

    improving_soup_grid = [soup_grid[row_index] for row_index in improving_rows]
    improving_ensemble_grid = [ensemble_grid[row_index] for row_index in improving_rows]
    render_heatmap_figure(
        [row_labels[row_index] for row_index in improving_rows], column_labels,
        improving_soup_grid, improving_ensemble_grid,
        fine_value_annotation_fn(improving_soup_grid, improving_ensemble_grid),
        fnames.results_figure_png(BEST_AVERAGE_VS_BEST_MODEL_IMPROVEMENTS),
        LABEL_COLUMN_WIDTH, ROW_HEIGHT, ANNOTATION_FONTSIZE,
    )

    # Step (5b): the summary figures.
    #   - "problem" (12 rows, one per equation/variant) stays its own figure.
    #   - "linearity", "width" and "constraint" share one color scale and stack into a single
    #     figure instead, one block per grouping with a gap in between.
    #────────────────────────────────────────────────────────────────────────────────────────────

    LABEL_COLUMN_WIDTH = 1.9           # figure width budget for row labels, in inches
    ROW_HEIGHT = 0.32                  # figure height per row, in inches (two-line annotation)
    ANNOTATION_FONTSIZE = 6.5

    problem_spec = GROUPINGS["problem"]
    soup_mean_grid, soup_std_grid, ensemble_mean_grid, ensemble_std_grid = grouping_grids["problem"]
    render_heatmap_figure(
        list(problem_spec["row_order"]), column_labels, soup_mean_grid, ensemble_mean_grid,
        mean_std_annotation_fn(soup_mean_grid, soup_std_grid, ensemble_mean_grid, ensemble_std_grid),
        fnames.results_figure_png(problem_spec["experiment_name"]),
        LABEL_COLUMN_WIDTH, ROW_HEIGHT, ANNOTATION_FONTSIZE,
    )

    STACKED_GROUPINGS = ("linearity", "width", "constraint")
    stacked_blocks = []
    for grouping_name in STACKED_GROUPINGS:
        spec = GROUPINGS[grouping_name]
        soup_mean_grid, soup_std_grid, ensemble_mean_grid, ensemble_std_grid = grouping_grids[grouping_name]
        stacked_blocks.append({
            "row_labels": list(spec["row_order"]),
            "soup_grid": soup_mean_grid,
            "ensemble_grid": ensemble_mean_grid,
            "annotate": mean_std_annotation_fn(soup_mean_grid, soup_std_grid, ensemble_mean_grid, ensemble_std_grid),
        })

    render_stacked_heatmap_figure(
        stacked_blocks, column_labels,
        fnames.results_figure_png(BEST_AVERAGE_VS_BEST_MODEL_SUMMARY_COMBINED),
        LABEL_COLUMN_WIDTH, ROW_HEIGHT, ANNOTATION_FONTSIZE,
    )
