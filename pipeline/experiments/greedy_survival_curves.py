import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import pandas as pd

from configuration import file_names as fnames
from configuration import regimes
from configuration.experiments import GREEDY_SURVIVAL_CURVES


# Routes and files definitions...

GREEDY_HISTORY_CSV = fnames.greedy_history_csv(fnames.SOUPS_ROOT)

DATA_CSV = fnames.results_data_csv(GREEDY_SURVIVAL_CURVES)
FIGURE_PNG = fnames.results_figure_png(GREEDY_SURVIVAL_CURVES)


class ColorStripHandler(HandlerBase):
    """
    Legend handler that draws a strip of solid color blocks (one per palette shade) instead
    of the usual line+marker, so the legend shows the actual family palette.
    """

    def __init__(self, colors):
        self.colors = colors
        super().__init__()

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        block_width = width / len(self.colors)
        blocks = []
        for i, color in enumerate(self.colors):
            blocks.append(Rectangle(
                (xdescent + i * block_width, ydescent), block_width, height,
                facecolor=color, edgecolor="white", linewidth=0.6, transform=trans,
            ))
        return blocks


# Helpers...

def survival_curve(kept_values, N):
    """
    Share of configs whose greedy kept at least k ingredients, k=1,...,N.
    """
    shares = []
    for k in range(1, N + 1):
        if len(kept_values) == 0:
            shares.append(float("nan"))
        else:
            shares.append(float((kept_values >= k).mean()))
    return shares


# Step (1): loading the data
#   - `greedy_history.csv` has one row per (configuration, k_sweep in 1,...,N);
#     the final row of each configuration (its own max k_sweep) holds the
#     greedy procedure real kept-ingredient count.
#   - Soup vs ensemble split follows the same filter convention as
#     `best_average_vs_best_model.py`: soup = not ensemble, ranked by physics
#     score; ensemble = the oracle regime, ranked by L2 (its only criterion).
#────────────────────────────────────────────────────────────────────────────────────────────

greedy_history = pd.read_csv(GREEDY_HISTORY_CSV)

N = int(greedy_history["k_sweep"].max())

group_columns = [
    "training_regime", "soup_regime", "matching_type",
    "problem", "arch", "ranking_criterion",
]
final_rows = greedy_history.groupby(group_columns, dropna=False)["k_sweep"].idxmax()
final_state = greedy_history.loc[final_rows]

soup_final = final_state[
    (final_state["soup_regime"] != regimes.SOUP_REGIME_ENSEMBLE)
    & (final_state["ranking_criterion"] == regimes.RANKING_CRITERION_PHYSICS)
]
ensemble_final = final_state[
    (final_state["soup_regime"] == regimes.SOUP_REGIME_ENSEMBLE)
    & (final_state["ranking_criterion"] == regimes.RANKING_CRITERION_L2)
]


# Step (2): training regimes and families
#────────────────────────────────────────────────────────────────────────────────────────────

training_regimes = regimes.TRAINING_REGIME_ORDER  # (independent, early, late)
regime_labels = {
    regimes.TRAINING_REGIME_INDEPENDENT: "indep.",
    regimes.TRAINING_REGIME_EARLY: "early",
    regimes.TRAINING_REGIME_LATE: "late",
}

families = ("soup", "ensemble")
family_data = {"soup": soup_final, "ensemble": ensemble_final}

ingredient_counts = []
for k in range(1, N + 1):
    ingredient_counts.append(k)


if __name__ == "__main__":

    # Step (3): sweep every (`training_regime`, `family`)
    #   - `family` in {"soup", "ensemble"}; soup pools every non-ensemble
    #     technique together.
    #   - Each curve shares are kept in `curves` for direct reuse by the
    #     figure, so Step (5) never re-reads or re-parses `greedy_history.csv.`
    #────────────────────────────────────────────────────────────────────────────────────────────

    data_rows = []
    curves = {}

    for training_regime in training_regimes:
        for family in families:
            rows = family_data[family]
            rows = rows[rows["training_regime"] == training_regime]
            kept_values = rows["num_accepted"]

            n_configs = int(len(kept_values))
            shares = survival_curve(kept_values, N)
            curves[(training_regime, family)] = shares

            for k, share in zip(ingredient_counts, shares):
                data_rows.append({
                    "training_regime": training_regime,
                    "family": family,
                    "k": k,
                    "share": share,
                    "n_configs": n_configs,
                })


    # Step (4): persist the aggregated CSV
    #────────────────────────────────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
    results = pd.DataFrame(data_rows)
    results.to_csv(DATA_CSV, index=False)


    # Step (5): the six-curve survival figure.
    #   - Marker shape = regime, hue = family (soup=red shades, ensemble=blue
    #     shades), lightness = regime within each family.
    #────────────────────────────────────────────────────────────────────────────────────────────

    # Figure appearance...
    FONT_SANS = ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]
    MATH_FONTSET = "cm"
    AXES_LINEWIDTH = 0.8

    X_LABEL = "number of ingredients, $k$"
    Y_LABEL = "share of configurations that get this far"

    # Same RdBu_r ramp as best_average_vs_best_model.py (soup = red half, ensemble = blue
    # half), sampled at symmetric positions so early/late stay visually distinct.
    SOUP_SHADE = {
        regimes.TRAINING_REGIME_INDEPENDENT: "#b1182b",
        regimes.TRAINING_REGIME_EARLY: "#e27b62",
        regimes.TRAINING_REGIME_LATE: "#f6af8e",
    }
    ENSEMBLE_SHADE = {
        regimes.TRAINING_REGIME_INDEPENDENT: "#2065ab",
        regimes.TRAINING_REGIME_EARLY: "#62a7ce",
        regimes.TRAINING_REGIME_LATE: "#9dcbe1",
    }
    REGIME_MARKER = {
        regimes.TRAINING_REGIME_INDEPENDENT: "o",
        regimes.TRAINING_REGIME_EARLY: "^",
        regimes.TRAINING_REGIME_LATE: "s",
    }
    SOUP_LINESTYLE = {
        regimes.TRAINING_REGIME_INDEPENDENT: "-",
        regimes.TRAINING_REGIME_EARLY: (0, (5.5, 2.5)),
        regimes.TRAINING_REGIME_LATE: "-",
    }

    LINE_WIDTH = 2.3
    MARKER_SIZE = 5.5
    FIGURE_SIZE = (3.3, 3.05)          # inches, single-column width

    MARKER_LEGEND_COLOR = "0.35"
    LEGEND_FONTSIZE = 9
    TICK_LABEL_FONTSIZE = 9

    FIGURE_DPI = 300
    SAVE_PAD = 0.02                    # inches kept around the trimmed bounding box

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_SANS,
        "mathtext.fontset": MATH_FONTSET,
        "axes.linewidth": AXES_LINEWIDTH,
    })

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    # Ensemble curves: all three regimes, solid, drawn first...
    for training_regime in training_regimes:
        ax.plot(
            ingredient_counts, curves[(training_regime, "ensemble")],
            marker=REGIME_MARKER[training_regime], linestyle="-",
            color=ENSEMBLE_SHADE[training_regime],
            lw=LINE_WIDTH, ms=MARKER_SIZE, zorder=3,
        )

    # Soup curves: independent, late, early...
    soup_draw_order = [regimes.TRAINING_REGIME_INDEPENDENT, regimes.TRAINING_REGIME_LATE, regimes.TRAINING_REGIME_EARLY]
    for training_regime in soup_draw_order:
        ax.plot(
            ingredient_counts, curves[(training_regime, "soup")],
            marker=REGIME_MARKER[training_regime], linestyle=SOUP_LINESTYLE[training_regime],
            color=SOUP_SHADE[training_regime],
            lw=LINE_WIDTH, ms=MARKER_SIZE, zorder=4,
        )

    ax.set_xticks(ingredient_counts)
    ax.set_xlim(0.75, N + 0.35)
    ax.set_ylim(-0.05, 1.07)
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1"])
    ax.set_xlabel(X_LABEL, fontsize=TICK_LABEL_FONTSIZE, labelpad=8)
    ax.set_ylabel(Y_LABEL, fontsize=TICK_LABEL_FONTSIZE)
    ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # Combined legend (family color strips + regime markers)...
    soup_colors = [SOUP_SHADE[training_regime] for training_regime in training_regimes]
    ensemble_colors = [ENSEMBLE_SHADE[training_regime] for training_regime in training_regimes]
    soup_handle, ensemble_handle = object(), object()

    marker_handles = []
    marker_labels = []
    for training_regime in training_regimes:
        marker_handles.append(Line2D(
            [], [], color=MARKER_LEGEND_COLOR, lw=0,
            marker=REGIME_MARKER[training_regime], ms=MARKER_SIZE,
        ))
        marker_labels.append(regime_labels[training_regime])

    ax.legend(
        [soup_handle, ensemble_handle] + marker_handles,
        ["soup", "ensemble"] + marker_labels,
        fontsize=LEGEND_FONTSIZE, loc="upper right", frameon=False,
        handletextpad=0.5, labelspacing=0.4, borderaxespad=0.5,
        handler_map={
            soup_handle: ColorStripHandler(soup_colors),
            ensemble_handle: ColorStripHandler(ensemble_colors),
        },
    )

    # Saving figure...
    os.makedirs(os.path.dirname(FIGURE_PNG), exist_ok=True)
    plt.savefig(FIGURE_PNG, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=SAVE_PAD)
    plt.close(fig)
