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
from utilities.evaluation import physics_score
from utilities.grids import build_grid
from utilities.persistence import (
    find_checkpoints, load_state_dict, load_state_dicts, load_grid, load_ranking,
    load_ingredients, resolve_ingredient, GridCache,
)
from configuration import file_names as fnames
from configuration import regimes
from configuration.architectures import ARCHITECTURES, PROBLEMS
from configuration.experiments import LOSS_BARRIER, DEGENERATE_PROBLEMS
from configuration.hyperparameters import (
    ACTIVATION, INITIALISER,
    NUM_PDE_TRAINING, NUM_BC_TRAINING, NUM_IC_TRAINING, NUM_TEST, SAMPLING_DISTRIBUTION,
)
from configuration.determinism import GLOBAL_RNG_SEED

dde.config.set_random_seed(GLOBAL_RNG_SEED)
from pipeline.experiments.best_average_vs_best_model import (
    training_regimes, regime_labels, problem_arch_pairs,
)
from pipeline.experiments.experiment_metrics import relative_loss_barrier, loss_barrier_frankle


# Routes and files definitions...

DATA_CSV = fnames.results_data_csv(LOSS_BARRIER)
FIGURE_PNG = fnames.results_figure_png(LOSS_BARRIER)

N_ALPHA_STEPS = 41   # np.linspace(0, 1, N_ALPHA_STEPS)

ALIGNMENT_SOURCES = (
    (regimes.SOUP_REGIME_GITREBASIN, fnames.git_rebasin_aligned_dir, "cooking/git_rebasin.py"),
    (regimes.SOUP_REGIME_SIGNREBASIN, fnames.sign_rebasin_aligned_dir, "cooking/sign_rebasin.py"),
)


# Helpers...

def sweep_alpha_models(soup_maker, state_dict_i, state_dict_j):
    """
    Walks theta(alpha) = alpha*theta_i + (1-alpha)*theta_j at N_ALPHA_STEPS points,
    yielding (alpha, model); alpha=1 -> theta_i, alpha=0 -> theta_j. Shared by this
    module (which scores physics_score at each point) and
    pipeline/experiments/interpolation_error.py (which scores l2_relative_error
    instead); only what is evaluated at each built model differs.
    """
    alphas = np.linspace(0.0, 1.0, N_ALPHA_STEPS)
    for alpha in alphas:
        model = soup_maker.interpolate(state_dict_i, state_dict_j, float(alpha), compiled=True)
        yield float(alpha), model


def anchor_pair(training_regime, problem_key, arch_key, tag="LOSS_BARRIER"):
    """
    Finds the rank_physics #1/#2 anchor pair (theta_i, theta_j) for one
    (training_regime, problem, arch) configuration.

    Returns:
        (seed_i, seed_j, state_dict_i, state_dict_j), or None (with a warning tagged
        `[<tag>]`) if fewer than 2 ranked seeds exist.
    """
    ranked_rows = load_ranking(training_regime, problem_key, arch_key)
    if len(ranked_rows) < 2:
        warnings.warn(
            f"[{tag}] Fewer than 2 ranked seeds for "
            f"{training_regime}/{problem_key}/{arch_key} in "
            f"outputs/ingredients/ranking.csv; skipping."
        )
        return None

    by_physics = sorted(ranked_rows, key=lambda row: row["rank_physics"])
    seed_i, seed_j = by_physics[0]["seed"], by_physics[1]["seed"]

    seed_to_ingredient = {
        row["seed"]: row["ingredient"] for row in load_ingredients(training_regime, problem_key, arch_key)
    }
    model_paths = [
        resolve_ingredient(training_regime, problem_key, arch_key, seed_to_ingredient[s])["ckpt_path"]
        for s in (seed_i, seed_j)
    ]
    checkpoints = find_checkpoints(model_paths)
    state_dict_i, state_dict_j = load_state_dicts(checkpoints)
    return seed_i, seed_j, state_dict_i, state_dict_j


def iter_alignment_variants(training_regime, problem_key, arch_key, seed_j, tag="LOSS_BARRIER"):
    """
    Yields (soup_regime, matching_type, aligned_state_dict_j) for each of the four
    post-alignment variants (git/sign rebasin x weight/activation matching) whose
    aligned theta_j has already been persisted by pipeline/cooking/git_rebasin.py and
    sign_rebasin.py (alignment is never recomputed here, only read back). A variant
    whose aligned checkpoint is missing is skipped, with a warning tagged `[<tag>]`.
    """
    for soup_regime, aligned_dir_fn, warn_script in ALIGNMENT_SOURCES:
        for alignment in regimes.MATCHING_TYPE_ORDER:
            aligned_dir = aligned_dir_fn(training_regime, problem_key, arch_key, alignment)
            aligned_path = fnames.aligned_ckpt(aligned_dir, regimes.RANKING_CRITERION_PHYSICS, seed_j)
            if not os.path.isfile(aligned_path):
                warnings.warn(
                    f"[{tag}] No aligned theta_j at {aligned_path}; "
                    f"run pipeline/{warn_script} for "
                    f"{training_regime}/{problem_key}/{arch_key} first. Skipping."
                )
                continue
            yield soup_regime, alignment, load_state_dict(aligned_path)


def _sweep_curve(soup_maker, problem, points, state_dict_i, state_dict_j):
    """
    Scores `physics_score` along the alpha sweep (see `sweep_alpha_models`).
    """
    alphas = []
    losses = []
    for alpha, model in sweep_alpha_models(soup_maker, state_dict_i, state_dict_j):
        scores = physics_score(problem, model, points)
        alphas.append(alpha)
        losses.append(scores["physics_score"])
    return np.array(alphas), losses


def _curve_row(training_regime, problem_key, arch_key, soup_regime, matching_type, seed_i, seed_j, alphas, losses):
    loss_i, loss_j = losses[-1], losses[0]  # alpha=1.0, alpha=0.0: exact endpoints of np.linspace
    barrier_frankle = loss_barrier_frankle(losses, loss_i, loss_j)
    print(
        f"[LOSS_BARRIER] {training_regime}/{problem_key}/{arch_key} "
        f"soup_regime={soup_regime} matching_type={matching_type or '-'}: "
        f"seeds {seed_i},{seed_j}  loss_i={loss_i:.3e}  loss_j={loss_j:.3e}  "
        f"barrier_frankle={barrier_frankle:.3e}"
    )
    return {
        "training_regime": training_regime,
        "problem": problem_key,
        "arch": arch_key,
        "soup_regime": soup_regime,
        "matching_type": matching_type,
        "seed_i": seed_i,
        "seed_j": seed_j,
        "loss_i": loss_i,
        "loss_j": loss_j,
        "barrier_frankle": barrier_frankle,
        "alphas": ", ".join(str(alpha) for alpha in alphas.tolist()),
        "losses": ", ".join(str(loss) for loss in losses),
    }


FONT_SANS = ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]
MATH_FONTSET = "cm"
AXES_LINEWIDTH = 0.8

X_LABEL = r"Interpolation, $\alpha$ $\left(\theta = \alpha\,\theta_i + (1-\alpha)\theta_j\right)$"
Y_LABEL = r"$\log_{10}\!\left(\frac{\mathrm{Score}(\theta)}{\max(\mathrm{Score}(\theta_i),\mathrm{Score}(\theta_j))}\right)$"

# Teal/orange (Okabe-Ito inspired), unrelated to the red/blue ramp used by the other figures;
# the best-case envelope takes Okabe-Ito blue so it reads as a different kind of object.
SERIES_COLOR = {"naive": "#666666", "weight": "#009e73", "activation": "#e69f00"}
SERIES_LABEL = {"naive": "pre-alignment", "weight": "WM", "activation": "AM"}
ENVELOPE_COLOR = "#0072b2"
ENVELOPE_LABEL = "best case (any method)"

# Which re-basin family the three median series are drawn from. The two families sit within
# ~0.1 orders of each other, so plotting both doubled the figure without adding a readable
# contrast; sign re-basin is the one that attains the lowest barriers, which is the relevant
# reading for a figure about whether ANY alignment connects the pair. The best-case envelope
# below still minimises over both families, so git re-basin is never absent from the claim.
MAIN_FIGURE_FAMILY = regimes.SOUP_REGIME_SIGNREBASIN

LINE_WIDTH = 2.0
# Weight matching is dashed because in `early`/`late` it lands exactly on the pre-alignment
# curve (it recovers the identity permutation there); a solid line would simply hide it.
SERIES_LINESTYLE = {"naive": "-", "weight": (0, (5, 2)), "activation": "-"}
ENVELOPE_LINE_WIDTH = 2.2
IQR_ALPHA = 0.18
PCTL_LINESTYLE = ":"
PCTL_LINEWIDTH = 0.9
# The 5-95% envelope is the widest element drawn, so it is what fixes the vertical scale.
# Turning it off keeps the median/IQR reading intact and lets the axes tighten around it.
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

FIGURE_DPI = 300
SAVE_PAD = 0.02                    # inches kept around the trimmed bounding box


# Parsing, stats and figure helpers...

def parse_curves(data_csv):
    """
    Reads `loss_barrier.csv` back and parses its `alphas`/`losses` string columns into
    float lists, asserting the cached sweep matches the current N_ALPHA_STEPS.

    Also refreshes the cached `barrier_frankle` column, which is recomputed from the
    stored `losses` curve rather than trusted: the column's reference convention changed
    from the flat average of the endpoints to the worse of the two (see
    experiment_metrics.loss_barrier_frankle), and recomputing is exact, so an existing
    CSV does not have to be deleted and its (expensive) alpha sweep re-run.

    Returns:
        (curves, alphas): the parsed DataFrame and the shared alpha grid.
    """
    curves = pd.read_csv(data_csv, keep_default_na=False)
    missing_columns = {"soup_regime", "matching_type"} - set(curves.columns)
    assert not missing_columns, (
        f"{data_csv} is missing {sorted(missing_columns)} (pre-alignment-only schema); "
        f"delete it and re-run to recompute with the current pre/post-alignment schema."
    )

    curves["alphas"] = curves["alphas"].apply(lambda s: [float(a) for a in s.split(", ")])
    curves["losses"] = curves["losses"].apply(lambda s: [float(l) for l in s.split(", ")])

    for row_alphas in curves["alphas"]:
        assert len(row_alphas) == N_ALPHA_STEPS, (
            f"Row with {len(row_alphas)} alpha steps found, expected {N_ALPHA_STEPS}; "
            f"delete {data_csv} and re-run to recompute with the current N_ALPHA_STEPS."
        )

    refreshed = [
        loss_barrier_frankle(row["losses"], row["loss_i"], row["loss_j"])
        for _, row in curves.iterrows()
    ]
    if not np.allclose(curves["barrier_frankle"].to_numpy(dtype=float), refreshed):
        curves["barrier_frankle"] = refreshed
        persisted = curves.copy()
        persisted["alphas"] = persisted["alphas"].apply(lambda xs: ", ".join(str(x) for x in xs))
        persisted["losses"] = persisted["losses"].apply(lambda xs: ", ".join(str(x) for x in xs))
        persisted.to_csv(data_csv, index=False)
        print(
            f"[LOSS_BARRIER] Rewrote `barrier_frankle` in {data_csv} against the worse endpoint "
            f"(was: the endpoints' flat average); the alpha sweep itself was reused untouched."
        )

    return curves, curves.iloc[0]["alphas"]


def build_stats(curves, alphas):
    """
    Turns the raw curves into everything the figure draws:

      - `stats`: median / IQR / 95th percentile of the relative curve
        log10(Score(theta(alpha)) / max(Score(theta_i),Score(theta_j))), per
        (`soup_regime`, `matching_type`, `training_regime`, alpha).
      - `envelope`: the actual curve of the single best-connected pair of each training
        regime.
      - `lmc_counts`: per training regime, how many configurations have at least one
        method with barrier <= 0 (i.e. genuinely linearly connected), out of how many.

    Returns:
        (stats, envelope, lmc_counts).
    """
    long_rows = []
    for _, row in curves.iterrows():
        ratios = relative_loss_barrier(row["losses"], row["loss_i"], row["loss_j"])

        for alpha_index, ratio in enumerate(ratios):
            long_rows.append({
                "soup_regime": row["soup_regime"],
                "matching_type": row["matching_type"],
                "training_regime": row["training_regime"],
                "alpha_index": alpha_index,
                "value": float(ratio),
            })

    long_results = pd.DataFrame(long_rows)

    stats = long_results.groupby(["soup_regime", "matching_type", "training_regime", "alpha_index"])["value"].agg(
        med="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75),
        q95=lambda s: s.quantile(0.95), n_pairs="count",
    ).reset_index()
    stats["alpha"] = stats["alpha_index"].map(lambda i: alphas[i])
    stats = stats.drop(columns=["alpha_index"])

    envelope_rows = []
    for training_regime in curves["training_regime"].unique():
        regime_curves = curves[curves["training_regime"] == training_regime].copy()
        candidates = regime_curves[~regime_curves["problem"].isin(DEGENERATE_PROBLEMS)]
        if not candidates.empty:
            regime_curves = candidates.copy()
        regime_curves["peak"] = [
            float(np.max(relative_loss_barrier(row["losses"], row["loss_i"], row["loss_j"])))
            for _, row in regime_curves.iterrows()
        ]
        best_row = regime_curves.loc[regime_curves["peak"].idxmin()]
        best_curve = relative_loss_barrier(best_row["losses"], best_row["loss_i"], best_row["loss_j"])
        print(
            f"[LOSS_BARRIER] {training_regime}: best-connected pair is "
            f"{best_row['problem']}/{best_row['arch']} "
            f"({best_row['soup_regime']}{'/' + best_row['matching_type'] if best_row['matching_type'] else ''}), "
            f"peak = {best_row['peak']:.3f}"
        )
        for alpha_index, value in enumerate(best_curve):
            envelope_rows.append({
                "training_regime": training_regime,
                "alpha": alphas[alpha_index],
                "best": float(value),
            })

    envelope = pd.DataFrame(envelope_rows)

    best_per_configuration = curves.groupby(
        ["training_regime", "problem", "arch"]
    )["barrier_frankle"].min().reset_index()
    lmc_counts = {}
    for training_regime, group in best_per_configuration.groupby("training_regime"):
        lmc_counts[training_regime] = (int((group["barrier_frankle"] <= 0).sum()), len(group))

    for training_regime, (connected, total) in lmc_counts.items():
        print(f"[LOSS_BARRIER] {training_regime}: {connected}/{total} configurations with barrier <= 0")

    return stats, envelope, lmc_counts


def render_barrier_figure(stats, envelope, lmc_counts, figure_png):
    """
    Draws loss_barrier.png: 1 row x 3 columns (training regime).

    Each panel carries the three median series (pre-alignment, weight matching, activation matching.

    Args:
        stats, envelope, lmc_counts: as returned by `build_stats`.
        figure_png: where to write the PNG.
    """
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

    def render_reference_lines(ax):
        ax.axhline(0, color="0.55", lw=0.9, zorder=1)              # ratio=0: the linear mode connectivity threshold
        ax.axvline(0.5, color="0.75", ls="--", lw=0.9, zorder=1)   # alpha=0.5: the naive two-model soup (uniform_soup of seed_i, seed_j)

    def render_annotation(ax, training_regime):
        connected, total = lmc_counts.get(training_regime, (0, 0))
        ax.text(
            0.03, -0.25, f"$B \\leq 0$: {connected}/{total}", transform=ax.get_yaxis_transform(),
            fontsize=ANNOTATION_FONTSIZE, color="0.35", ha="left", va="top",
            bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="none", alpha=0.7),
        )

    def render_panel(ax, training_regime):
        render_reference_lines(ax)
        render_series(ax, series_subset(regimes.SOUP_REGIME_NAIVE, "", training_regime), "naive")
        render_series(ax, series_subset(MAIN_FIGURE_FAMILY, regimes.WEIGHT_MATCHING, training_regime), "weight")
        render_series(ax, series_subset(MAIN_FIGURE_FAMILY, regimes.ACTIVATION_MATCHING, training_regime), "activation")
        render_envelope(ax, training_regime)
        render_annotation(ax, training_regime)

        ax.set_xlim(0.0, 1.0)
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

    os.makedirs(os.path.dirname(figure_png), exist_ok=True)
    plt.savefig(figure_png, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=SAVE_PAD)
    plt.close(fig)


if __name__ == "__main__":

    # Step (1): building the raw curves if they are not cached yet
    #   - Each row walks
    #               theta(alpha) = alpha*theta_i + (1-alpha)*theta_j
    #     where theta_i is the top-ranked model (`rank_physics` #1, the fixed anchor) and
    #     theta_j is the #2-ranked model of one (`training_regime`, `problem`, `arch`)
    #     configuration, either as-is ("naive"/pre-alignment) or re-basin-aligned onto theta_i.
    #───────────────────────────────────────────────────────────────────────────────────────────────

    if not os.path.isfile(DATA_CSV):
        curve_rows = []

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

            # Building/loading the tasting grid (X_tasting), held out from certification...
            tasting_grid_path = fnames.grid_npz(fnames.TASTING_GRIDS_ROOT, problem_key)
            if not os.path.isfile(tasting_grid_path):
                X_tasting = build_grid(problem, fnames.TASTING_GRID)
                GridCache(fnames.TASTING_GRIDS_ROOT).save_grid(problem, **X_tasting)
            else:
                X_tasting = load_grid(tasting_grid_path)
            points = (X_tasting["X_pde"], X_tasting["X_bc"], X_tasting["X_ic"], X_tasting["u_ic"])

            soup_maker = SoupMaker(
                problem=problem, layer_sizes=architecture, activation=ACTIVATION, initialiser=INITIALISER,
            )

            for training_regime in training_regimes:

                pair = anchor_pair(training_regime, problem_key, arch_key, tag="LOSS_BARRIER")
                if pair is None:
                    continue
                seed_i, seed_j, state_dict_i, state_dict_j = pair

                # Pre-alignment ("naive") curve: interpolating the raw checkpoints directly...
                alphas, losses = _sweep_curve(soup_maker, problem, points, state_dict_i, state_dict_j)
                curve_rows.append(_curve_row(
                    training_regime, problem_key, arch_key, regimes.SOUP_REGIME_NAIVE, "",
                    seed_i, seed_j, alphas, losses,
                ))

                # Post-alignment curves: reading back what the pipeline already aligned and persisted for this combination...
                for soup_regime, alignment, aligned_state_dict_j in iter_alignment_variants(
                    training_regime, problem_key, arch_key, seed_j, tag="LOSS_BARRIER",
                ):
                    alphas, losses = _sweep_curve(soup_maker, problem, points, state_dict_i, aligned_state_dict_j)
                    curve_rows.append(_curve_row(
                        training_regime, problem_key, arch_key, soup_regime, alignment,
                        seed_i, seed_j, alphas, losses,
                    ))

        os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
        pd.DataFrame(curve_rows).to_csv(DATA_CSV, index=False)


    # Step (2): parsing the cached curves back, refreshing `barrier_frankle` if its reference
    #           convention has moved on (see `parse_curves`)
    #────────────────────────────────────────────────────────────────────────────────────────────

    curves, ALPHAS = parse_curves(DATA_CSV)


    # Step (3): median/IQR/95% per series, the best-case envelope, and the connectivity counts
    #────────────────────────────────────────────────────────────────────────────────────────────

    stats, envelope, lmc_counts = build_stats(curves, ALPHAS)


    # Step (4): loss_barrier.png
    #────────────────────────────────────────────────────────────────────────────────────────────

    render_barrier_figure(stats, envelope, lmc_counts, FIGURE_PNG)
