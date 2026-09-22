import os
os.environ["DDE_BACKEND"] = "pytorch"

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import libraries.deepxde as dde

from equations.cauchy_problem import CauchyProblemHC
from utilities.soup_maker import SoupMaker
from utilities.evaluation import l2_relative_error
from utilities.persistence import build_model
from utilities.plot import build_plot_title
from configuration import file_names as fnames
from configuration import regimes
from configuration.architectures import ARCHITECTURES, PROBLEMS
from configuration.experiments import INTERPOLATION_ERROR, APPENDIX_SUFFIX, DEGENERATE_PROBLEMS
from configuration.hyperparameters import (
    ACTIVATION, INITIALISER,
    NUM_PDE_TRAINING, NUM_BC_TRAINING, NUM_IC_TRAINING, NUM_TEST, SAMPLING_DISTRIBUTION,
)
from configuration.determinism import GLOBAL_RNG_SEED

dde.config.set_random_seed(GLOBAL_RNG_SEED)
from pipeline.experiments.best_average_vs_best_model import (
    training_regimes, regime_labels, problem_arch_pairs,
)
from pipeline.experiments.loss_barrier import N_ALPHA_STEPS, sweep_alpha_models, anchor_pair, iter_alignment_variants
from pipeline.experiments.experiment_metrics import relative_loss_barrier, error_barrier_frankle


# Routes and files definitions...

DATA_CSV = fnames.results_data_csv(INTERPOLATION_ERROR)
FIGURE_PNG = fnames.results_figure_png(INTERPOLATION_ERROR)
FIGURE_APX_PNG = fnames.results_figure_png(INTERPOLATION_ERROR, suffix=APPENDIX_SUFFIX)

EXPECTED_COLUMNS = {
    "training_regime", "problem", "arch", "soup_regime", "matching_type",
    "seed_i", "seed_j", "l2_i", "l2_j", "l2_midpoint", "error_barrier", "alphas", "l2_errors",
}

# The representative configuration for the midpoint error map.
REPRESENTATIVE_TRAINING_REGIME = regimes.TRAINING_REGIME_INDEPENDENT
REPRESENTATIVE_PROBLEM = "helmholtz_hc"
REPRESENTATIVE_ARCH = "E1"


# Helpers...

def _setup_problem(problem_key, arch_key):
    is_hc = issubclass(PROBLEMS[problem_key], CauchyProblemHC)
    num_boundary = 0 if is_hc else NUM_BC_TRAINING
    num_initial  = 0 if is_hc else NUM_IC_TRAINING

    problem = PROBLEMS[problem_key](
        num_domain=NUM_PDE_TRAINING,
        num_boundary=num_boundary,
        num_initial=num_initial,
        num_test=NUM_TEST,
        train_distribution=SAMPLING_DISTRIBUTION,
    )
    return problem, ARCHITECTURES[arch_key]


def _sweep_l2_curve(soup_maker, X_ref, u_ref, state_dict_i, state_dict_j):
    """
    Scores `l2_relative_error` against (X_ref, u_ref) along the alpha sweep (see
    `sweep_alpha_models` in loss_barrier.py) instead of `physics_score`.
    """
    alphas = []
    l2_errors = []
    for alpha, model in sweep_alpha_models(soup_maker, state_dict_i, state_dict_j):
        alphas.append(alpha)
        l2_errors.append(l2_relative_error(u_ref, model.predict(X_ref)))
    return np.array(alphas), l2_errors


def _curve_row(training_regime, problem_key, arch_key, soup_regime, matching_type, seed_i, seed_j, alphas, l2_errors):
    l2_i, l2_j = l2_errors[-1], l2_errors[0]  # alpha=1.0, alpha=0.0: exact endpoints of np.linspace
    mid_index = N_ALPHA_STEPS // 2            # N_ALPHA_STEPS is odd, so alphas[mid_index] == 0.5 exactly
    l2_midpoint = l2_errors[mid_index]
    error_barrier = error_barrier_frankle(l2_errors, l2_i, l2_j)
    print(
        f"[INTERPOLATION_ERROR] {training_regime}/{problem_key}/{arch_key} "
        f"soup_regime={soup_regime} matching_type={matching_type or '-'}: "
        f"seeds {seed_i},{seed_j}  l2_i={l2_i:.3e}  l2_j={l2_j:.3e}  "
        f"l2_midpoint={l2_midpoint:.3e}  error_barrier={error_barrier:.3e}"
    )
    return {
        "training_regime": training_regime,
        "problem": problem_key,
        "arch": arch_key,
        "soup_regime": soup_regime,
        "matching_type": matching_type,
        "seed_i": seed_i,
        "seed_j": seed_j,
        "l2_i": l2_i,
        "l2_j": l2_j,
        "l2_midpoint": l2_midpoint,
        "error_barrier": error_barrier,
        "alphas": ", ".join(str(alpha) for alpha in alphas.tolist()),
        "l2_errors": ", ".join(str(l2_error) for l2_error in l2_errors),
    }


if __name__ == "__main__":

    # Step (1): building or loading the cached raw curves
    #   - Same anchor pair (rank_physics #1/#2) and same pre-/post-alignment variants as loss_barrier.
    #──────────────────────────────────────────────────────────────────────────────────────────────────

    if os.path.isfile(DATA_CSV):
        curves = pd.read_csv(DATA_CSV, keep_default_na=False)
        missing_columns = EXPECTED_COLUMNS - set(curves.columns)
        assert not missing_columns, (
            f"{DATA_CSV} is missing {sorted(missing_columns)}; "
            f"delete it and re-run to recompute with the current schema."
        )
    else:
        curve_rows = []

        for problem_key, arch_key in problem_arch_pairs:

            # Setting up the problem (equation + architecture)...
            problem, architecture = _setup_problem(problem_key, arch_key)
            X_ref, u_ref = problem.ref_data()

            soup_maker = SoupMaker(
                problem=problem, layer_sizes=architecture, activation=ACTIVATION, initialiser=INITIALISER,
            )

            for training_regime in training_regimes:

                pair = anchor_pair(training_regime, problem_key, arch_key, tag="INTERPOLATION_ERROR")
                if pair is None:
                    continue
                seed_i, seed_j, state_dict_i, state_dict_j = pair

                # Pre-alignment ("naive") curve: interpolating the raw checkpoints directly...
                alphas, l2_errors = _sweep_l2_curve(soup_maker, X_ref, u_ref, state_dict_i, state_dict_j)
                curve_rows.append(_curve_row(
                    training_regime, problem_key, arch_key, regimes.SOUP_REGIME_NAIVE, "",
                    seed_i, seed_j, alphas, l2_errors,
                ))

                # Post-alignment curves: reading back what the pipeline already aligned and persisted for this combination...
                for soup_regime, alignment, aligned_state_dict_j in iter_alignment_variants(
                    training_regime, problem_key, arch_key, seed_j, tag="INTERPOLATION_ERROR",
                ):
                    alphas, l2_errors = _sweep_l2_curve(soup_maker, X_ref, u_ref, state_dict_i, aligned_state_dict_j)
                    curve_rows.append(_curve_row(
                        training_regime, problem_key, arch_key, soup_regime, alignment,
                        seed_i, seed_j, alphas, l2_errors,
                    ))

        os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
        curves = pd.DataFrame(curve_rows)
        curves.to_csv(DATA_CSV, index=False)


    # Step (2): parsing alphas/l2_errors back into aligned float lists
    #────────────────────────────────────────────────────────────────────────────────────────────

    curves["alphas"] = curves["alphas"].apply(lambda s: [float(a) for a in s.split(", ")])
    curves["l2_errors"] = curves["l2_errors"].apply(lambda s: [float(e) for e in s.split(", ")])

    for row_alphas in curves["alphas"]:
        assert len(row_alphas) == N_ALPHA_STEPS, (
            f"Row with {len(row_alphas)} alpha steps found, expected {N_ALPHA_STEPS}; "
            f"delete {DATA_CSV} and re-run to recompute with the current N_ALPHA_STEPS."
        )

    ALPHAS = curves.iloc[0]["alphas"]

    refreshed_barriers = [
        error_barrier_frankle(row["l2_errors"], row["l2_i"], row["l2_j"])
        for _, row in curves.iterrows()
    ]
    if not np.allclose(curves["error_barrier"].to_numpy(dtype=float), refreshed_barriers):
        curves["error_barrier"] = refreshed_barriers
        persisted = curves.copy()
        persisted["alphas"] = persisted["alphas"].apply(lambda xs: ", ".join(str(x) for x in xs))
        persisted["l2_errors"] = persisted["l2_errors"].apply(lambda xs: ", ".join(str(x) for x in xs))
        persisted.to_csv(DATA_CSV, index=False)
        print(
            f"[INTERPOLATION_ERROR] Rewrote `error_barrier` in {DATA_CSV} against the worse endpoint "
            f"(was: the endpoints' flat average); the alpha sweep itself was reused untouched."
        )


    # Step (3): the relative error curve per row
    #────────────────────────────────────────────────────────────────────────────────────────────

    long_rows = []
    for _, row in curves.iterrows():
        ratios = relative_loss_barrier(row["l2_errors"], row["l2_i"], row["l2_j"])

        for alpha_index, ratio in enumerate(ratios):
            long_rows.append({
                "soup_regime": row["soup_regime"],
                "matching_type": row["matching_type"],
                "training_regime": row["training_regime"],
                "alpha_index": alpha_index,
                "value": float(ratio),
            })

    long_results = pd.DataFrame(long_rows)


    # Step (4): aggregating median/IQR/5-95% per (`soup_regime`, `matching_type`, `training_regime`, `alpha`)
    #───────────────────────────────────────────────────────────────────────────────────────────────────────────

    stats = long_results.groupby(["soup_regime", "matching_type", "training_regime", "alpha_index"])["value"].agg(
        med="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75),
        q95=lambda s: s.quantile(0.95), n_pairs="count",
    ).reset_index()
    stats["alpha"] = stats["alpha_index"].map(lambda i: ALPHAS[i])
    stats = stats.drop(columns=["alpha_index"])

    envelope_rows = []
    for training_regime in curves["training_regime"].unique():
        regime_curves = curves[curves["training_regime"] == training_regime].copy()
        candidates = regime_curves[~regime_curves["problem"].isin(DEGENERATE_PROBLEMS)]
        if not candidates.empty:
            regime_curves = candidates.copy()
        regime_curves["relative_peak"] = [
            float(np.max(row["l2_errors"]) / max(row["l2_i"], row["l2_j"]))
            for _, row in regime_curves.iterrows()
        ]
        best_row = regime_curves.loc[regime_curves["relative_peak"].idxmin()]
        print(
            f"[INTERPOLATION_ERROR] {training_regime}: best-connected pair is "
            f"{best_row['problem']}/{best_row['arch']} "
            f"({best_row['soup_regime']}{'/' + best_row['matching_type'] if best_row['matching_type'] else ''}), "
            f"peak = {np.log10(best_row['relative_peak']):.3f}"
        )
        for alpha_index, value in enumerate(
            relative_loss_barrier(best_row["l2_errors"], best_row["l2_i"], best_row["l2_j"])
        ):
            envelope_rows.append({
                "training_regime": training_regime,
                "alpha": ALPHAS[alpha_index],
                "best": float(value),
            })

    envelope = pd.DataFrame(envelope_rows)

    # How many configurations are linearly connected in L2...
    best_per_configuration = curves.groupby(
        ["training_regime", "problem", "arch"]
    )["error_barrier"].min().reset_index()
    lmc_counts = {}
    for training_regime, group in best_per_configuration.groupby("training_regime"):
        lmc_counts[training_regime] = (int((group["error_barrier"] <= 0).sum()), len(group))
        connected, total = lmc_counts[training_regime]
        print(f"[INTERPOLATION_ERROR] {training_regime}: {connected}/{total} configurations with B' <= 0")

    naive_rows = curves[curves["soup_regime"] == regimes.SOUP_REGIME_NAIVE]
    trivial_reference = {}
    for training_regime, group in naive_rows.groupby("training_regime"):
        trivial_reference[training_regime] = float(
            np.median(-np.log10(group[["l2_i", "l2_j"]].max(axis=1)))
        )


    # Step (5): interpolation_error.png
    #   - 1 row x 3 columns (training regime).
    #   - Each panel: pre-alignment, post-alignment weight matching, post-alignment activation
    #     matching (median + IQR + 95% each), plus the best-connected pair of the regime and
    #     the count of linearly connected configurations.
    #   - Two horizontal references: y=0 (the connectivity threshold, i.e. theta(alpha) no worse
    #     than the worse of the two endpoints) and the trivial predictor u==0 (dashed, labelled
    #     only on the rightmost panel), plus the alpha=1/2 rule where the two-model soup lives.
    #────────────────────────────────────────────────────────────────────────────────────────────

    # Figure appearance...
    FONT_SANS = ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]
    MATH_FONTSET = "cm"
    AXES_LINEWIDTH = 0.8

    X_LABEL = r"Interpolation, $\alpha$ $\left(\theta = \alpha\,\theta_i + (1-\alpha)\theta_j\right)$"
    Y_LABEL = r"$\log_{10}\!\left(\frac{e_{L^2}(u_{\theta(\alpha)})}{\max(e_{L^2}(u_{\theta_i}),e_{L^2}(u_{\theta_j}))}\right)$"

    SERIES_COLOR = {"naive": "#666666", "weight": "#cc79a7", "activation": "#d55e00"}
    SERIES_LABEL = {"naive": "pre-alignment", "weight": "WM", "activation": "AM"}

    ENVELOPE_COLOR = "#56b4e9"
    ENVELOPE_LABEL = "best case (any method)"

    # Which re-basin family the three median series are drawn from
    MAIN_FIGURE_FAMILY = regimes.SOUP_REGIME_SIGNREBASIN

    LINE_WIDTH = 2.0

    SERIES_LINESTYLE = {"naive": "-", "weight": (0, (5, 2)), "activation": "-"}
    ENVELOPE_LINE_WIDTH = 2.2
    IQR_ALPHA = 0.18
    PCTL_LINESTYLE = ":"
    PCTL_LINEWIDTH = 0.9

    SHOW_PERCENTILE_BAND = True

    PANEL_WIDTH = 2.35                 # inches, per regime panel
    PANEL_HEIGHT = 2.6                 # inches
    WSPACE = 0.2                       # horizontal gap between panels
    TOP_MARGIN = 0.35                  # inches reserved above the panels, for the titles
    TICKS_AND_XLABEL_HEIGHT = 0.45     # inches reserved right below the axes, for ticks + xlabel
    LEGEND_GAP = 0.03                  # inches between the xlabel row and the legend row
    LEGEND_ROW_HEIGHT = 0.15           # inches reserved for the legend row itself

    TICK_LABEL_FONTSIZE = 9
    TITLE_FONTSIZE = 9
    ANNOTATION_FONTSIZE = 7.5
    LEGEND_FONTSIZE = 9
    TRIVIAL_LABEL_FONTSIZE = 7

    ANNOTATION_Y = -0.25               # data units: where the B' <= 0 count sits, under the threshold rule
    Y_AXIS_BOTTOM = -0.62              # data units: the gap kept under the threshold rule, for that count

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
    figure_height = PANEL_HEIGHT + TOP_MARGIN + bottom_margin

    def series_subset(soup_regime, matching_type, training_regime):
        subset = stats[
            (stats["soup_regime"] == soup_regime)
            & (stats["matching_type"] == matching_type)
            & (stats["training_regime"] == training_regime)
        ]
        return subset.sort_values("alpha")

    def render_series(ax, subset, series):
        color = SERIES_COLOR[series]
        ax.fill_between(subset["alpha"], subset["q25"], subset["q75"], color=color, alpha=IQR_ALPHA, lw=0, zorder=2)
        if SHOW_PERCENTILE_BAND:
            ax.plot(subset["alpha"], subset["q95"], ls=PCTL_LINESTYLE, color=color, lw=PCTL_LINEWIDTH, alpha=0.9, zorder=2)
        ax.plot(subset["alpha"], subset["med"], ls=SERIES_LINESTYLE[series], color=color, lw=LINE_WIDTH, zorder=3)

    def render_envelope(ax, training_regime):
        subset = envelope[envelope["training_regime"] == training_regime].sort_values("alpha")
        ax.plot(subset["alpha"], subset["best"], "-", color=ENVELOPE_COLOR, lw=ENVELOPE_LINE_WIDTH, zorder=4)

    def render_reference_lines(ax, training_regime):
        ax.axhline(0, color="0.55", lw=0.9, zorder=1)              # ratio=0: the linear mode connectivity threshold
        ax.axvline(0.5, color="0.75", ls="--", lw=0.9, zorder=1)   # alpha=0.5: the naive two-model soup (uniform_soup of seed_i, seed_j)
        ax.axhline(trivial_reference[training_regime], color="0.55", ls="--", lw=0.9, zorder=1)  # trivial predictor u=0

    def render_annotation(ax, training_regime):
        connected, total = lmc_counts.get(training_regime, (0, 0))
        ax.text(
            0.03, ANNOTATION_Y, f"$B' \\leq 0$: {connected}/{total}", transform=ax.get_yaxis_transform(),
            fontsize=ANNOTATION_FONTSIZE, color="0.35", ha="left", va="top",
            bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="none", alpha=0.7),
        )

    def render_panel(ax, training_regime):
        render_reference_lines(ax, training_regime)
        render_series(ax, series_subset(regimes.SOUP_REGIME_NAIVE, "", training_regime), "naive")
        render_series(ax, series_subset(MAIN_FIGURE_FAMILY, regimes.WEIGHT_MATCHING, training_regime), "weight")
        render_series(ax, series_subset(MAIN_FIGURE_FAMILY, regimes.ACTIVATION_MATCHING, training_regime), "activation")
        render_envelope(ax, training_regime)
        render_annotation(ax, training_regime)

        ax.set_xlim(0.0, 1.0)

        ax.set_ylim(bottom=Y_AXIS_BOTTOM)
        ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig, axes = plt.subplots(
        nrows=1, ncols=3, figsize=(figure_width, figure_height),
        sharex=True, sharey=True, gridspec_kw={"wspace": WSPACE},
    )
    fig.subplots_adjust(
        top=1 - TOP_MARGIN / figure_height,
        bottom=bottom_margin / figure_height,
    )

    for column, training_regime in enumerate(training_regimes):
        ax = axes[column]
        render_panel(ax, training_regime)
        ax.set_title(regime_labels[training_regime], fontsize=TITLE_FONTSIZE)
        if column == 1:
            ax.set_xlabel(X_LABEL, fontsize=TICK_LABEL_FONTSIZE)

    axes[0].set_ylabel(Y_LABEL, fontsize=TICK_LABEL_FONTSIZE)

    last_training_regime = training_regimes[-1]
    axes[-1].text(
        0.97, trivial_reference[last_training_regime], "u = 0",
        transform=axes[-1].get_yaxis_transform(),
        fontsize=TRIVIAL_LABEL_FONTSIZE, color="0.45", ha="right", va="bottom",
    )

    legend_handles = [
        Line2D([], [], color=SERIES_COLOR["naive"], lw=LINE_WIDTH, label=SERIES_LABEL["naive"]),
        Line2D([], [], color=SERIES_COLOR["weight"], ls=SERIES_LINESTYLE["weight"], lw=LINE_WIDTH, label=SERIES_LABEL["weight"]),
        Line2D([], [], color=SERIES_COLOR["activation"], lw=LINE_WIDTH, label=SERIES_LABEL["activation"]),
        Line2D([], [], color=ENVELOPE_COLOR, lw=ENVELOPE_LINE_WIDTH, label=ENVELOPE_LABEL),
        Patch(facecolor="0.45", alpha=IQR_ALPHA, label="IQR"),
    ]
    if SHOW_PERCENTILE_BAND:
        legend_handles.append(
            Line2D([], [], color="0.45", ls=PCTL_LINESTYLE, lw=PCTL_LINEWIDTH, label="95%")
        )
    fig.legend(
        handles=legend_handles, fontsize=LEGEND_FONTSIZE, loc="center",
        bbox_to_anchor=(0.5, 0.5 * LEGEND_ROW_HEIGHT / figure_height), ncol=len(legend_handles), frameon=False,
        handletextpad=0.5, columnspacing=1.3, handlelength=1.8,
    )

    os.makedirs(os.path.dirname(FIGURE_PNG), exist_ok=True)
    plt.savefig(FIGURE_PNG, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=SAVE_PAD)
    plt.close(fig)
