import os
os.environ["DDE_BACKEND"] = "pytorch"

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import libraries.deepxde as dde

from equations.cauchy_problem import CauchyProblemHC
from utilities.soup_maker import SoupMaker
from utilities.evaluation import l2_norm, l2_relative_error
from utilities.persistence import (
    find_checkpoints, load_state_dict, load_state_dicts,
    load_ingredients, resolve_ingredient,
)
from configuration import file_names as fnames
from configuration import regimes
from configuration.architectures import ARCHITECTURES, PROBLEMS
from configuration.experiments import NONLINEAR_DISTORTION, APPENDIX_SUFFIX
from configuration.hyperparameters import (
    ACTIVATION, INITIALISER,
    NUM_PDE_TRAINING, NUM_BC_TRAINING, NUM_IC_TRAINING, NUM_TEST, SAMPLING_DISTRIBUTION,
)
from configuration.determinism import GLOBAL_RNG_SEED

dde.config.set_random_seed(GLOBAL_RNG_SEED)
from pipeline.experiments.best_average_vs_best_model import (
    training_regimes, regime_labels, problem_arch_pairs,
)
from pipeline.experiments.experiment_metrics import EPS, nonlinear_distortion, relative_nonlinear_distortion


# Routes and files definitions...

SOUPS_CSV = fnames.soups_csv(fnames.SOUPS_ROOT)

DATA_CSV = fnames.results_data_csv(NONLINEAR_DISTORTION)
FIGURE_PNG = fnames.results_figure_png(NONLINEAR_DISTORTION)
FIGURE_APX_PNG = fnames.results_figure_png(NONLINEAR_DISTORTION, suffix=APPENDIX_SUFFIX)

SHARE_SUFFIX = "_share"
FIGURE_SHARE_PNG = fnames.results_figure_png(NONLINEAR_DISTORTION, suffix=SHARE_SUFFIX)

METHODS = (
    (regimes.SOUP_REGIME_NAIVE, ""),
    (regimes.SOUP_REGIME_GITREBASIN, regimes.WEIGHT_MATCHING),
    (regimes.SOUP_REGIME_GITREBASIN, regimes.ACTIVATION_MATCHING),
    (regimes.SOUP_REGIME_SIGNREBASIN, regimes.WEIGHT_MATCHING),
    (regimes.SOUP_REGIME_SIGNREBASIN, regimes.ACTIVATION_MATCHING),
)
METHOD_LABELS = {
    (regimes.SOUP_REGIME_NAIVE, ""): "naive",
    (regimes.SOUP_REGIME_GITREBASIN, regimes.WEIGHT_MATCHING): "git rebasin / weight",
    (regimes.SOUP_REGIME_GITREBASIN, regimes.ACTIVATION_MATCHING): "git rebasin / activation",
    (regimes.SOUP_REGIME_SIGNREBASIN, regimes.WEIGHT_MATCHING): "sign rebasin / weight",
    (regimes.SOUP_REGIME_SIGNREBASIN, regimes.ACTIVATION_MATCHING): "sign rebasin / activation",
}
ALIGNED_DIR_FN = {
    regimes.SOUP_REGIME_GITREBASIN: fnames.git_rebasin_aligned_dir,
    regimes.SOUP_REGIME_SIGNREBASIN: fnames.sign_rebasin_aligned_dir,
}
ALIGNMENT_WARN_SCRIPT = {
    regimes.SOUP_REGIME_GITREBASIN: "cooking/git_rebasin.py",
    regimes.SOUP_REGIME_SIGNREBASIN: "cooking/sign_rebasin.py",
}

EXPECTED_COLUMNS = {
    "training_regime", "problem", "arch", "soup_regime", "matching_type", "k_sweep", "seeds",
    "distortion_l2", "distortion_relative", "l2_reference_norm",
    "l2_relative_error_soup", "l2_relative_error_ensemble", "linearity", "constraint",
}


# Helpers...

_LINEAR_PROBLEMS = {"convection", "heat", "helmholtz"}

def _linearity_of(problem):
    base = problem[:-3] if problem.endswith("_hc") else problem
    if base in _LINEAR_PROBLEMS:
        return "linear"
    return "nonlinear"

def _constraint_of(problem):
    if problem.endswith("_hc"):
        return "hard-constrained"
    return "soft-constrained"


def record(training_regime, problem, arch, soup_regime, matching_type, k, seeds,
           distortion_l2, distortion_relative, l2_reference_norm,
           l2_relative_error_soup, l2_relative_error_ensemble):
    return {
        "training_regime": training_regime,
        "problem": problem,
        "arch": arch,
        "soup_regime": soup_regime,
        "matching_type": matching_type,
        "k_sweep": k,
        "seeds": fnames.seed_list(seeds),
        "distortion_l2": distortion_l2,
        "distortion_relative": distortion_relative,
        "l2_reference_norm": l2_reference_norm,
        "l2_relative_error_soup": l2_relative_error_soup,
        "l2_relative_error_ensemble": l2_relative_error_ensemble,
        "linearity": _linearity_of(problem),
        "constraint": _constraint_of(problem),
    }


if __name__ == "__main__":

    # Step (1): building or loading the cached raw distortion rows...
    #───────────────────────────────────────────────────────────────────────────────────────────────

    soups = pd.read_csv(SOUPS_CSV)

    """
    SELECT * FROM soups
    WHERE soup_regime = 'naive' AND soup_type = 'uniform' AND ranking_criterion = 'score'
    """
    naive_uniform = soups[
        (soups["soup_regime"] == regimes.SOUP_REGIME_NAIVE)
        & (soups["soup_type"] == regimes.SOUP_TYPE_UNIFORM)
        & (soups["ranking_criterion"] == regimes.RANKING_CRITERION_PHYSICS)
    ]

    if os.path.isfile(DATA_CSV):
        results = pd.read_csv(DATA_CSV, keep_default_na=False)
        missing_columns = EXPECTED_COLUMNS - set(results.columns)
        assert not missing_columns, (
            f"{DATA_CSV} is missing {sorted(missing_columns)}; "
            f"delete it and re-run to recompute with the current schema."
        )

        for (training_regime, problem_key, arch_key), group in naive_uniform.groupby(
            ["training_regime", "problem", "arch"],
        ):
            N_group = int(group["k_sweep"].max())
            existing_ks = set(results.loc[
                (results["training_regime"] == training_regime)
                & (results["problem"] == problem_key)
                & (results["arch"] == arch_key),
                "k_sweep",
            ])
            expected_ks = set(range(1, N_group + 1))
            assert existing_ks == expected_ks, (
                f"{DATA_CSV} covers k={sorted(existing_ks)} for {training_regime}/{problem_key}/{arch_key}, "
                f"expected k=1..{N_group}; delete it and re-run to recompute with the current k range."
            )
    else:
        data_rows = []

        for problem_key, arch_key in problem_arch_pairs:

            # Setting up the problem (equation + architecture)...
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
            architecture = ARCHITECTURES[arch_key]
            soup_maker = SoupMaker(
                problem=problem, layer_sizes=architecture, activation=ACTIVATION, initialiser=INITIALISER,
            )

            X_ref, u_ref = problem.ref_data()
            l2_reference_norm = float(np.linalg.norm(u_ref))

            for training_regime in training_regimes:
                group = naive_uniform[
                    (naive_uniform["training_regime"] == training_regime)
                    & (naive_uniform["problem"] == problem_key)
                    & (naive_uniform["arch"] == arch_key)
                ]
                if group.empty:
                    warnings.warn(
                        f"[NONLINEAR_DISTORTION] No naive/uniform soup rows for "
                        f"{training_regime}/{problem_key}/{arch_key} in {SOUPS_CSV}; "
                        f"run pipeline/cooking/soups.py first. Skipping."
                    )
                    continue
                N = int(group["k_sweep"].max())

                seed_to_ingredient = {
                    row["seed"]: row["ingredient"]
                    for row in load_ingredients(training_regime, problem_key, arch_key)
                }

                for k in range(1, N + 1):
                    k_row = group[group["k_sweep"] == k]
                    if k_row.empty:
                        warnings.warn(
                            f"[NONLINEAR_DISTORTION] No naive/uniform soup row for "
                            f"{training_regime}/{problem_key}/{arch_key} k_sweep={k} in {SOUPS_CSV}; "
                            f"run pipeline/cooking/soups.py first. Skipping."
                        )
                        continue
                    seeds = [int(s) for s in k_row.iloc[0]["seeds"].split(", ")]

                    model_paths = [
                        resolve_ingredient(training_regime, problem_key, arch_key, seed_to_ingredient[s])["ckpt_path"]
                        for s in seeds
                    ]
                    checkpoints = find_checkpoints(model_paths)
                    raw_state_dicts = load_state_dicts(checkpoints)

                    for soup_regime, matching_type in METHODS:
                        if soup_regime == regimes.SOUP_REGIME_NAIVE:
                            state_dicts = raw_state_dicts
                        else:
                            aligned_dir = ALIGNED_DIR_FN[soup_regime](training_regime, problem_key, arch_key, matching_type)
                            state_dicts = []
                            missing_seed = None
                            for seed in seeds:
                                aligned_path = fnames.aligned_ckpt(aligned_dir, regimes.RANKING_CRITERION_PHYSICS, seed)
                                if not os.path.isfile(aligned_path):
                                    missing_seed = (seed, aligned_path)
                                    break
                                state_dicts.append(load_state_dict(aligned_path))
                            if missing_seed is not None:
                                seed, aligned_path = missing_seed
                                warnings.warn(
                                    f"[NONLINEAR_DISTORTION] No aligned checkpoint at {aligned_path}; "
                                    f"run pipeline/{ALIGNMENT_WARN_SCRIPT[soup_regime]} for "
                                    f"{training_regime}/{problem_key}/{arch_key} first. Skipping."
                                )
                                continue

                        soup_model = soup_maker.uniform_soup(state_dicts, compiled=True)
                        ensemble_model = soup_maker.uniform_ensemble(state_dicts)

                        u_soup = soup_model.predict(X_ref)
                        u_ensemble = ensemble_model.predict(X_ref)

                        delta = nonlinear_distortion(u_ensemble, u_soup)
                        distortion_l2 = l2_norm(delta)
                        distortion_relative = relative_nonlinear_distortion(u_ensemble, u_soup, u_ref)
                        l2_relative_error_soup = l2_relative_error(u_ref, u_soup)
                        l2_relative_error_ensemble = l2_relative_error(u_ref, u_ensemble)

                        data_rows.append(record(
                            training_regime, problem_key, arch_key, soup_regime, matching_type, k, seeds,
                            distortion_l2, distortion_relative, l2_reference_norm,
                            l2_relative_error_soup, l2_relative_error_ensemble,
                        ))

                        print(
                            f"[NONLINEAR_DISTORTION] {training_regime}/{problem_key}/{arch_key} "
                            f"soup_regime={soup_regime} matching_type={matching_type or '-'} k={k}: "
                            f"distortion_l2={distortion_l2:.3e}  distortion_relative={distortion_relative:.3e}"
                        )

        os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
        results = pd.DataFrame(data_rows)
        results.to_csv(DATA_CSV, index=False)


    # Step (2): the log10 relative-distortion column, the explanatory-share column, and the k
    #   range, shared by the three figures
    #   - Delta_NL is 0 by construction at k=1 (a single ingredient's soup and ensemble are the
    #     same model), so it is excluded from the plotted range; see K_PLOT_MIN below.
    #────────────────────────────────────────────────────────────────────────────────────────────

    K_PLOT_MIN = 2

    results["log10_distortion"] = np.log10(np.maximum(results["distortion_relative"], EPS))

    soup_absolute_error = results["l2_relative_error_soup"] * results["l2_reference_norm"]
    results["distortion_share"] = results["distortion_l2"] / np.maximum(soup_absolute_error, EPS)

    N = int(results["k_sweep"].max())
    ingredient_counts = list(range(K_PLOT_MIN, N + 1))
    linearity_order = ("linear", "nonlinear")


    # Step (3): aggregating median/IQR/5-95%
    #────────────────────────────────────────────────────────────────────────────────────────────

    def aggregate(group_keys, column="log10_distortion"):
        curves = {}
        for key, group in results.groupby(group_keys):
            s = group.groupby("k_sweep")[column]
            stats = pd.DataFrame({
                "med": s.median(), "q25": s.quantile(0.25), "q75": s.quantile(0.75),
                "q05": s.quantile(0.05), "q95": s.quantile(0.95),
            })
            curves[key] = stats.reindex(ingredient_counts)
        return curves

    main_curves = aggregate(["training_regime", "linearity"])
    appendix_curves = aggregate(["training_regime", "soup_regime", "matching_type", "linearity"])
    share_curves = aggregate(["training_regime", "linearity"], column="distortion_share")


    # Step (4): the figures
    #   - (4a) is the main figure: 1x3 panels (one per training regime), the soup/ensemble
    #     distortion pooled by linearity across every method and (problem, arch) pair.
    #   - (4b) is the appendix: 5x3 panels (method x training regime), same series convention,
    #     documenting the method dependence without crowding the main figure.
    #   - (4c) stacks (4a) over the same pools measured as a share of the soup's own error: how
    #     big the distortion is, and how much of the failure it accounts for, on one x axis. The
    #     share row is a linear axis.
    #────────────────────────────────────────────────────────────────────────────────────────────

    # Figure appearance...
    FONT_SANS = ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]
    MATH_FONTSET = "cm"
    AXES_LINEWIDTH = 0.8

    X_LABEL = "number of ingredients, $k$"
    Y_DISTORTION_LABEL = r"$\log_{10}\!\left(\|\Delta_{\mathrm{NL}}\|_{L^2} / \|u^{\star}\|_{L^2}\right)$"
    Y_SHARE_LABEL = r"$\|\Delta_{\mathrm{NL}}\|_{L^2} / \|u(\cdot\,;\bar{\boldsymbol{\theta}}) - u^{\star}\|_{L^2}$"

    LINEARITY_COLOR = {"linear": "#E69F00", "nonlinear": "#009E73"}  # colourblind-safe (Okabe-Ito)

    LINE_WIDTH = 2.0
    IQR_ALPHA = 0.18
    PCTL_LINESTYLE = ":"
    PCTL_LINEWIDTH = 0.9

    SHOW_PERCENTILE_BAND = True

    PANEL_WIDTH = 2.35                 # inches, per regime panel
    PANEL_HEIGHT = 2.6                 # inches
    STACKED_PANEL_HEIGHT = 1.6         # inches, per row of the two-row stacked figure
    SHARE_HEADROOM = 1.06              # multiplies the largest drawn share to set the top of the axis
    
    SHARE_LINESTYLE = {"linear": (0, (5, 2)), "nonlinear": "-"}
    WSPACE = 0.08                      # horizontal gap between panels
    HSPACE = 0.12                      # vertical gap between rows (appendix figure only)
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
        Line2D([], [], color=LINEARITY_COLOR["linear"], lw=LINE_WIDTH, label="linear PDEs"),
        Line2D([], [], color=LINEARITY_COLOR["nonlinear"], lw=LINE_WIDTH, label="nonlinear PDEs"),
        Patch(facecolor="0.45", alpha=IQR_ALPHA, label="IQR"),
    ]
    if SHOW_PERCENTILE_BAND:
        legend_handles.append(
            Line2D([], [], color="0.45", ls=PCTL_LINESTYLE, lw=PCTL_LINEWIDTH, label="5-95%")
        )

    def render_series(ax, subset, color, linestyle="-"):
        ax.fill_between(subset.index, subset["q25"], subset["q75"], color=color, alpha=IQR_ALPHA, lw=0, zorder=2)
        if SHOW_PERCENTILE_BAND:
            ax.plot(subset.index, subset["q05"], ls=PCTL_LINESTYLE, color=color, lw=PCTL_LINEWIDTH, alpha=0.9, zorder=2)
            ax.plot(subset.index, subset["q95"], ls=PCTL_LINESTYLE, color=color, lw=PCTL_LINEWIDTH, alpha=0.9, zorder=2)
        ax.plot(subset.index, subset["med"], ls=linestyle, color=color, lw=LINE_WIDTH, zorder=3)

    def render_panel(ax, curves, key_prefix, linestyles=None, order=None):
        for linearity in (order or linearity_order):
            key = key_prefix + (linearity,)
            if key not in curves:
                continue
            linestyle = "-" if linestyles is None else linestyles[linearity]
            render_series(ax, curves[key], LINEARITY_COLOR[linearity], linestyle=linestyle)

        ax.set_xticks(ingredient_counts)
        ax.set_xlim(K_PLOT_MIN - 0.25, N + 0.35)
        ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    # Step (4a): the main figure.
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

    for column, (ax, training_regime) in enumerate(zip(axes, training_regimes)):
        render_panel(ax, main_curves, (training_regime,))
        ax.set_title(regime_labels[training_regime], **TITLE_KWARGS)
        if column == 1:
            ax.set_xlabel(X_LABEL, fontsize=TICK_LABEL_FONTSIZE)

    axes[0].set_ylabel(Y_DISTORTION_LABEL, fontsize=TICK_LABEL_FONTSIZE)

    fig.legend(
        handles=legend_handles, fontsize=LEGEND_FONTSIZE, loc="center",
        bbox_to_anchor=(0.5, 0.5 * LEGEND_ROW_HEIGHT / figure_height), ncol=len(legend_handles), frameon=False,
        handletextpad=0.5, columnspacing=1.3, handlelength=1.8,
    )

    os.makedirs(os.path.dirname(FIGURE_PNG), exist_ok=True)
    plt.savefig(FIGURE_PNG, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=SAVE_PAD)
    plt.close(fig)

    # Step (4b): the appendix figure.
    #────────────────────────────────────────────────────────────────────────────────────────────

    figure_height_apx = len(METHODS) * PANEL_HEIGHT + (len(METHODS) - 1) * HSPACE + TOP_MARGIN + bottom_margin
    fig, axes = plt.subplots(
        nrows=len(METHODS), ncols=3, figsize=(figure_width, figure_height_apx),
        sharex=True, sharey="row", gridspec_kw={"wspace": WSPACE, "hspace": HSPACE},
    )
    fig.subplots_adjust(
        top=1 - TOP_MARGIN / figure_height_apx,
        bottom=bottom_margin / figure_height_apx,
    )

    for row_index, (soup_regime, matching_type) in enumerate(METHODS):
        for column, training_regime in enumerate(training_regimes):
            ax = axes[row_index, column]
            render_panel(ax, appendix_curves, (training_regime, soup_regime, matching_type))
            if row_index == 0:
                ax.set_title(regime_labels[training_regime], **TITLE_KWARGS)
            if row_index == len(METHODS) - 1 and column == 1:
                ax.set_xlabel(X_LABEL, fontsize=TICK_LABEL_FONTSIZE)

        axes[row_index, 0].set_ylabel(Y_DISTORTION_LABEL, fontsize=TICK_LABEL_FONTSIZE)
        axes[row_index, 0].text(
            -0.42, 0.5, METHOD_LABELS[(soup_regime, matching_type)], rotation=90,
            transform=axes[row_index, 0].transAxes,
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

    # Step (4c): the stacked figure.
    #   - Top row: exactly the panels of (4a).
    #   - Bottom row: the same pools measured as a fraction of the soup's own error, on a linear
    #     axis. A share of 1 means the distortion is the whole of the soup's error, which is what
    #     the superposition argument predicts wherever the ensemble is an exact solution.
    #   - The rows share the x axis, so only the bottom one carries ticks and the label.
    #────────────────────────────────────────────────────────────────────────────────────────────

    share_top = SHARE_HEADROOM * max(
        curve[["q75", "q95"] if SHOW_PERCENTILE_BAND else ["q75"]].to_numpy().max()
        for curve in share_curves.values()
    )

    figure_height_stacked = (
        2 * STACKED_PANEL_HEIGHT + HSPACE + TOP_MARGIN + bottom_margin
    )
    fig, axes = plt.subplots(
        nrows=2, ncols=3, figsize=(figure_width, figure_height_stacked),
        sharex=True, sharey="row", gridspec_kw={"wspace": WSPACE, "hspace": HSPACE},
    )
    fig.subplots_adjust(
        top=1 - TOP_MARGIN / figure_height_stacked,
        bottom=bottom_margin / figure_height_stacked,
    )

    for column, training_regime in enumerate(training_regimes):
        render_panel(axes[0, column], main_curves, (training_regime,))
        axes[0, column].set_title(regime_labels[training_regime], **TITLE_KWARGS)

        ax = axes[1, column]

        render_panel(ax, share_curves, (training_regime,), linestyles=SHARE_LINESTYLE,
                     order=tuple(reversed(linearity_order)))
        ax.set_ylim(0.0, share_top)
        if column == 1:
            ax.set_xlabel(X_LABEL, fontsize=TICK_LABEL_FONTSIZE)

    axes[0, 0].set_ylabel(Y_DISTORTION_LABEL, fontsize=TICK_LABEL_FONTSIZE)
    axes[1, 0].set_ylabel(Y_SHARE_LABEL, fontsize=TICK_LABEL_FONTSIZE)

    # the legend's linear swatch is dashed here, matching the share row
    stacked_legend_handles = [
        Line2D([], [], color=LINEARITY_COLOR["linear"], ls=SHARE_LINESTYLE["linear"],
               lw=LINE_WIDTH, label="linear PDEs"),
    ] + legend_handles[1:]
    fig.legend(
        handles=stacked_legend_handles, fontsize=LEGEND_FONTSIZE, loc="center",
        bbox_to_anchor=(0.5, 0.5 * LEGEND_ROW_HEIGHT / figure_height_stacked),
        ncol=len(stacked_legend_handles), frameon=False,
        handletextpad=0.5, columnspacing=1.3, handlelength=1.8,
    )

    os.makedirs(os.path.dirname(FIGURE_SHARE_PNG), exist_ok=True)
    plt.savefig(FIGURE_SHARE_PNG, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=SAVE_PAD)
    plt.close(fig)
