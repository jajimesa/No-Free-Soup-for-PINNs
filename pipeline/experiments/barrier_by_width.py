import os
os.environ["DDE_BACKEND"] = "pytorch"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configuration import file_names as fnames
from configuration import regimes
from configuration.architectures import ARCHITECTURES
from configuration.experiments import BARRIER_BY_WIDTH, LOSS_BARRIER, INTERPOLATION_ERROR
from pipeline.experiments.best_average_vs_best_model import training_regimes, regime_labels
from pipeline.experiments.experiment_metrics import relative_loss_barrier


# Routes and files definitions...

DATA_CSV = fnames.results_data_csv(BARRIER_BY_WIDTH)
FIGURE_PNG = fnames.results_figure_png(BARRIER_BY_WIDTH)

LOSS_BARRIER_CSV = fnames.results_data_csv(LOSS_BARRIER)
INTERPOLATION_ERROR_CSV = fnames.results_data_csv(INTERPOLATION_ERROR)

METRICS = (
    ("score", LOSS_BARRIER_CSV, "losses", "loss_i", "loss_j"),
    ("l2", INTERPOLATION_ERROR_CSV, "l2_errors", "l2_i", "l2_j"),
)


# Helpers...

def hidden_width(arch_key):
    """The hidden-layer width of an architecture, read off its layer sizes (depth is fixed at 4)."""
    return int(ARCHITECTURES[arch_key][1])


def best_barrier_per_configuration(curves_csv, curve_column, endpoint_i, endpoint_j):
    """
    The best barrier each configuration attains, over the five parameter-space methods
    available to it (pre-alignment plus git/sign rebasin x weight/activation matching):

        min over methods of  log10( sup_alpha M(theta(alpha)) / max(M(theta_i),M(theta_j)) )

    where M is the physics score or the relative L2 error depending on the source CSV. The
    minimum, rather than the median, because the question this figure answers is whether width
    lets ANY alignment connect the pair -- the same reduction soup_vs_barrier.py's
    `barrier_best` uses.

    Returns:
        A DataFrame with one row per (training_regime, problem, arch), carrying `barrier_best`
        and the method that attained it.
    """
    curves = pd.read_csv(curves_csv, keep_default_na=False)

    rows = []
    for (training_regime, problem, arch), group in curves.groupby(["training_regime", "problem", "arch"]):
        peaks = []
        for _, row in group.iterrows():
            curve = [float(value) for value in row[curve_column].split(", ")]
            peaks.append((
                float(np.max(relative_loss_barrier(curve, row[endpoint_i], row[endpoint_j]))),
                row["soup_regime"],
                row["matching_type"],
            ))
        barrier_best, soup_regime, matching_type = min(peaks)
        rows.append({
            "training_regime": training_regime,
            "problem": problem,
            "arch": arch,
            "width": hidden_width(arch),
            "barrier_best": barrier_best,
            "barrier_best_method": soup_regime,
            "barrier_best_matching_type": matching_type,
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":

    # Step (1): reducing both cached sweeps to one best barrier per configuration
    #────────────────────────────────────────────────────────────────────────────────────────────

    for _, curves_csv, _, _, _ in METRICS:
        assert os.path.isfile(curves_csv), (
            f"{curves_csv} not found; run pipeline/experiments/loss_barrier.py and "
            f"interpolation_error.py first -- this script only re-reads their cached sweeps."
        )

    frames = []
    for metric, curves_csv, curve_column, endpoint_i, endpoint_j in METRICS:
        frame = best_barrier_per_configuration(curves_csv, curve_column, endpoint_i, endpoint_j)
        frame.insert(0, "metric", metric)
        frames.append(frame)

    results = pd.concat(frames, ignore_index=True)

    os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
    results.to_csv(DATA_CSV, index=False)

    # Median / IQR / 95th percentile over the twelve problems sharing a width
    stats = results.groupby(["metric", "training_regime", "width"])["barrier_best"].agg(
        med="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75),
        q05=lambda s: s.quantile(0.05), q95=lambda s: s.quantile(0.95), n_problems="count",
    ).reset_index()

    for (metric, training_regime), group in stats.groupby(["metric", "training_regime"]):
        print(
            f"[BARRIER_BY_WIDTH] {metric}/{training_regime}: median by width "
            + ", ".join(f"{int(row.width)}: {row.med:.2f}" for row in group.itertuples())
        )


    # Step (2): barrier_by_width.png
    #────────────────────────────────────────────────────────────────────────────────────────────

    # Figure appearance...
    FONT_SANS = ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]
    MATH_FONTSET = "cm"
    AXES_LINEWIDTH = 0.8

    Y_LABEL = "hidden width"
    X_LABEL = {
        "score": r"$\log_{10}\!\left(1 + B(\boldsymbol{\theta}_i,\boldsymbol{\theta}_j)\;/\;\max\left(\mathcal{L}(\boldsymbol{\theta}_i),\mathcal{L}(\boldsymbol{\theta}_j)\right)\right)$",
        "l2": r"$\log_{10}\!\left(1 + B'(\boldsymbol{\theta}_i,\boldsymbol{\theta}_j)\;/\;\max\left(e_{L^2}(\boldsymbol{\theta}_i),e_{L^2}(\boldsymbol{\theta}_j)\right)\right)$",
    }
    PANEL_TITLE = {"score": "physics score", "l2": "relative $L^2$ error"}

    REGIME_COLOR = {
        regimes.TRAINING_REGIME_INDEPENDENT: "#0077BB",
        regimes.TRAINING_REGIME_EARLY: "#EE3377",
        regimes.TRAINING_REGIME_LATE: "#33BBEE",
    }

    MARKER = "o"
    MARKER_SIZE = 6.0
    IQR_LINEWIDTH = 3.4
    IQR_ALPHA = 0.35
    PCTL_LINEWIDTH = 0.9
    PCTL_ALPHA = 0.5

    ROW_GAP = 1.0                      # data units between consecutive widths of a regime
    GROUP_GAP = 0.8                    # extra data units between regimes
    MARGIN_ROWS = 0.9                  # data units kept above the first row and below the last

    BRACKET_X = -0.150                 # axes fraction: where the bracket's spine sits
    BRACKET_ARM = 0.022                # axes fraction: how far its two arms reach right
    BRACKET_OVERHANG = 0.45            # data units the bracket extends past its outer rows
    BRACKET_LINEWIDTH = 1.0
    REGIME_LABEL_X = -0.170            # axes fraction: right edge of the regime label

    PANEL_WIDTH = 3.55                 # inches, per metric panel
    PANEL_HEIGHT = 2.35                # inches
    WSPACE = 0.12                      # horizontal gap between panels
    TOP_MARGIN = 0.35                  # inches reserved above the panels, for the titles
    TICKS_AND_XLABEL_HEIGHT = 0.60     # inches reserved right below the axes, for ticks + xlabel

    TICK_LABEL_FONTSIZE = 9
    TITLE_FONTSIZE = 9
    REGIME_LABEL_FONTSIZE = 9
    THRESHOLD_LABEL_FONTSIZE = 7

    FIGURE_DPI = 300
    SAVE_PAD = 0.02                    # inches kept around the trimmed bounding box

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_SANS,
        "mathtext.fontset": MATH_FONTSET,
        "axes.linewidth": AXES_LINEWIDTH,
    })

    figure_width = 2 * PANEL_WIDTH + WSPACE
    figure_height = PANEL_HEIGHT + TOP_MARGIN + TICKS_AND_XLABEL_HEIGHT

    WIDTHS = sorted(results["width"].unique())
    row_position = []
    y = 0.0
    for _ in training_regimes:
        for _ in WIDTHS:
            row_position.append(y)
            y += ROW_GAP
        y += GROUP_GAP

    def render_panel(ax, metric):
        ax.axvline(0, color="0.55", ls="--", lw=0.9, zorder=1)   # x=0: the linear mode connectivity threshold

        row = 0
        for training_regime in training_regimes:
            color = REGIME_COLOR[training_regime]
            for width in WIDTHS:
                cell = stats[
                    (stats["metric"] == metric)
                    & (stats["training_regime"] == training_regime)
                    & (stats["width"] == width)
                ].iloc[0]
                ax.plot(
                    [cell["q05"], cell["q95"]], [row_position[row]] * 2, "-",
                    color=color, lw=PCTL_LINEWIDTH, alpha=PCTL_ALPHA, zorder=2,
                )
                ax.plot(
                    [cell["q25"], cell["q75"]], [row_position[row]] * 2, "-",
                    color=color, lw=IQR_LINEWIDTH, alpha=IQR_ALPHA, zorder=3,
                )
                ax.plot(
                    [cell["med"]], [row_position[row]], MARKER, color=color, ms=MARKER_SIZE,
                    markeredgecolor="white", markeredgewidth=0.7, zorder=4,
                )
                row += 1

        ax.set_xlabel(X_LABEL[metric], fontsize=TICK_LABEL_FONTSIZE)
        ax.set_title(PANEL_TITLE[metric], fontsize=TITLE_FONTSIZE)
        ax.annotate(
            "LMC", xy=(0, 1), xycoords=ax.get_xaxis_transform(), xytext=(3, -2),
            textcoords="offset points", fontsize=THRESHOLD_LABEL_FONTSIZE, color="0.45",
            ha="left", va="top",
        )
        ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig, axes = plt.subplots(
        nrows=1, ncols=2, figsize=(figure_width, figure_height),
        sharey=True, gridspec_kw={"wspace": WSPACE},
    )
    fig.subplots_adjust(
        top=1 - TOP_MARGIN / figure_height,
        bottom=TICKS_AND_XLABEL_HEIGHT / figure_height,
    )

    metrics_order = [metric for metric, _, _, _, _ in METRICS]
    for column, metric in enumerate(metrics_order):
        render_panel(axes[column], metric)

    # The width rows, and the bracket that gathers each regime's three of them.
    first_ax = axes[0]
    first_ax.set_yticks(row_position)
    first_ax.set_yticklabels([str(width) for _ in training_regimes for width in WIDTHS])
    first_ax.set_ylim(row_position[-1] + MARGIN_ROWS, row_position[0] - MARGIN_ROWS)

    bracket_transform = first_ax.get_yaxis_transform()
    for index, training_regime in enumerate(training_regimes):
        color = REGIME_COLOR[training_regime]
        rows = row_position[index * len(WIDTHS):(index + 1) * len(WIDTHS)]
        top, bottom = rows[0] - BRACKET_OVERHANG, rows[-1] + BRACKET_OVERHANG
        first_ax.plot(
            [BRACKET_X] * 2, [top, bottom], "-", color=color, lw=BRACKET_LINEWIDTH,
            transform=bracket_transform, clip_on=False,
        )
        for arm in (top, bottom):
            first_ax.plot(
                [BRACKET_X, BRACKET_X + BRACKET_ARM], [arm] * 2, "-", color=color,
                lw=BRACKET_LINEWIDTH, transform=bracket_transform, clip_on=False,
            )
        first_ax.text(
            REGIME_LABEL_X, rows[len(WIDTHS) // 2], regime_labels[training_regime],
            transform=bracket_transform, fontsize=REGIME_LABEL_FONTSIZE, color=color,
            ha="right", va="center",
        )

    first_ax.annotate(
        Y_LABEL, xy=(-0.012, 1.0), xycoords="axes fraction",
        xytext=(0, plt.rcParams["axes.titlepad"]), textcoords="offset points",
        fontsize=TICK_LABEL_FONTSIZE, ha="right", va="baseline",
    )

    os.makedirs(os.path.dirname(FIGURE_PNG), exist_ok=True)
    plt.savefig(FIGURE_PNG, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=SAVE_PAD)
    plt.close(fig)
