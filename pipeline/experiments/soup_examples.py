import os
os.environ["DDE_BACKEND"] = "pytorch"

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from matplotlib.transforms import offset_copy
import numpy as np
import libraries.deepxde as dde

from equations.cauchy_problem import CauchyProblemHC
from utilities.soup_maker import SoupMaker
from utilities.evaluation import l2_relative_error
from utilities.persistence import load_state_dict
from configuration import file_names as fnames
from configuration import regimes
from configuration.architectures import ARCHITECTURES, PROBLEMS
from configuration.experiments import SOUP_EXAMPLES
from configuration.hyperparameters import (
    ACTIVATION, INITIALISER,
    NUM_PDE_TRAINING, NUM_BC_TRAINING, NUM_IC_TRAINING, NUM_TEST, SAMPLING_DISTRIBUTION,
)
from configuration.determinism import GLOBAL_RNG_SEED

dde.config.set_random_seed(GLOBAL_RNG_SEED)

from pipeline.experiments.best_average_vs_best_model import problem_arch_pairs
from pipeline.experiments.loss_barrier import anchor_pair


# Routes and files definitions...

FIGURES_DIR = os.path.join(fnames.RESULTS_FIGURES_ROOT, SOUP_EXAMPLES)

# The reference architecture 
REFERENCE_ARCH_SUFFIX = "2"

TRAINING_REGIME = regimes.TRAINING_REGIME_INDEPENDENT
SOUP_REGIME = regimes.SOUP_REGIME_SIGNREBASIN
SOUP_TYPE = regimes.SOUP_TYPE_UNIFORM
MATCHING_TYPE = regimes.WEIGHT_MATCHING
RANKING_CRITERION = regimes.RANKING_CRITERION_PHYSICS


FONT_SCALE = 2.0                   # multiplies matplotlib's 10pt default
MATH_SCALE = 1.25                  # math size relative to the text around it (cm sets smaller than DejaVu)
AXES_LINEWIDTH = 1.8               # frames and ticks, ~0.55pt printed
TICK_LENGTH = 6.5                  # 2pt printed, as the field panels of interpolation_error.py
PANEL_HEIGHT = 4.0                 # inches of canvas per panel
ROW_GAP = 1.5                      # inches between component rows, for ticks, x label and the next title
PANEL_GAP = 0.065                  # gap between panels and between a panel and its colorbar, in panel widths
SPACER = 0.30                      # width of the empty column holding the shared colorbar
CBAR_WIDTH = 0.07                  # colorbar width, in panel widths
TITLE_PAD = 14                     # points between a panel and its title
TOP_MARGIN = 1.3                   # inches reserved above the panels, for titles and the tag
BOTTOM_MARGIN = 0.80               # inches reserved below, for ticks and the x label
LEFT, RIGHT = 0.072, 0.918         # figure fractions, set by the widest labels (burgers left, heat_hc right)
TICK_BINS = 4                      # MaxNLocator bins per axis
CBAR_SCALE_GAP = 0.06             # gap below a colorbar for its power-of-ten factor, in panel heights

BASE_FONTSIZE = 10 * FONT_SCALE
MATH_FONTSIZE = BASE_FONTSIZE * MATH_SCALE
TAG_FONTSIZE = 11 * FONT_SCALE
COMPLEX_PARTS = (r"\Re", r"\Im")   # components of a complex solution, in output order
FIGURE_DPI = 300

FIELD_CMAP = "RdBu_r"
ERROR_CMAP = "magma_r"


# Helpers...

def aligned_partner(training_regime, problem_key, arch_key, seed_j):
    """
    Reads back theta_j as Sign Re-Basin/weight matching aligned it onto the anchor,
    which is the state the soup of this figure averages. Returns None (with a warning)
    if the cooking pipeline has not produced it.
    """
    aligned_dir = fnames.sign_rebasin_aligned_dir(training_regime, problem_key, arch_key, MATCHING_TYPE)
    aligned_path = fnames.aligned_ckpt(aligned_dir, RANKING_CRITERION, seed_j)
    if not os.path.isfile(aligned_path):
        warnings.warn(
            f"[SOUP_EXAMPLES] No aligned theta_j at {aligned_path}; "
            f"run pipeline/cooking/sign_rebasin.py for "
            f"{training_regime}/{problem_key}/{arch_key} first. Skipping."
        )
        return None
    return load_state_dict(aligned_path)


def track_tag(problem_key, arch_key, training_regime=TRAINING_REGIME, soup_regime=SOUP_REGIME,
              soup_type=SOUP_TYPE, matching_type=MATCHING_TYPE):
    """
    Full track of the soup as `training/soup/type/matching/problem/arch`, in typewriter type
    (the matching level is dropped for the naive soup, which has none).
    """
    parts = [training_regime, soup_regime, soup_type, matching_type, problem_key, arch_key]
    parts = [part for part in parts if part]
    track = "/".join(parts).replace("_", r"\_")
    return rf"$\mathtt{{{track}}}$"


def component_math(problem, k):
    """
    Math for output component k under the figure's three roles: the best ingredient, the
    soup, and the soup's absolute error against the reference u^\star. Subscripting best/soup
    keeps the two field panels from both calling their quantity plain u, which is also what
    lets the error formula name the soup unambiguously.
    """
    name = problem.output_names[k]
    if problem.is_complex:
        part = COMPLEX_PARTS[k]
        best_math  = rf"{part}(u_{{\mathrm{{best}}}})"
        soup_math  = rf"{part}(u_{{\mathrm{{soup}}}})"
        error_math = rf"|{part}(u_{{\mathrm{{soup}}}} - u^{{\star}})|"
        best_error_math = rf"|{part}(u_{{\mathrm{{best}}}} - u^{{\star}})|"
    else:
        best_math  = rf"{name}_{{\mathrm{{best}}}}"
        soup_math  = rf"{name}_{{\mathrm{{soup}}}}"
        error_math = rf"|{name}_{{\mathrm{{soup}}}} - {name}^{{\star}}|"
        best_error_math = rf"|{name}_{{\mathrm{{best}}}} - {name}^{{\star}}|"
    return best_math, soup_math, error_math, best_error_math


def title_above(ax, parts):
    """
    Title from (text, is_math) parts, with the math drawn MATH_SCALE times larger than the
    words, centred TITLE_PAD points above the panel.
    """
    areas = []
    for text, is_math in parts:
        size = MATH_FONTSIZE if is_math else BASE_FONTSIZE
        areas.append(TextArea(text, textprops={"fontsize": size}))
    packer = HPacker(children=areas, align="baseline", pad=0, sep=0)
    anchor = offset_copy(ax.transAxes, fig=ax.figure, y=TITLE_PAD, units="points")
    ax.add_artist(AnchoredOffsetbox(
        loc="lower center", child=packer, pad=0, borderpad=0, frameon=False,
        bbox_to_anchor=(0.5, 1.0), bbox_transform=anchor,
    ))


class FixedOrderFormatter(ScalarFormatter):
    """
    Colorbar ticks divided by a fixed power of ten, with matplotlib's own offset text hidden
    (it sits on top of the colorbar, against the frame and the panel title).
    """

    def __init__(self, order):
        super().__init__(useMathText=True)
        self.order = order

    def _set_order_of_magnitude(self):
        self.orderOfMagnitude = self.order

    def get_offset(self):
        return ""


def add_colorbar(fig, im, cax):
    """
    Colorbar whose power-of-ten factor, when matplotlib would use one, is written below the
    bar instead of above it.
    """
    colorbar = fig.colorbar(im, cax=cax)
    peak = max(abs(v) for v in im.get_clim())
    if peak > 0:
        order = int(np.floor(np.log10(peak)))
        low, high = plt.rcParams["axes.formatter.limits"]
        if order <= low or order >= high:
            cax.yaxis.set_major_formatter(FixedOrderFormatter(order))
            cax.text(0.0, -CBAR_SCALE_GAP, rf"$\times 10^{{{order}}}$", transform=cax.transAxes,
                     ha="left", va="top", fontsize=BASE_FONTSIZE)
    return colorbar


def heatmap(ax, x_vals, t_vals, U, cmap, labels, show_xlabel=True, show_ylabel=True, **pcolor_kwargs):

    im = ax.pcolormesh(x_vals, t_vals, U, cmap=cmap, shading="auto", **pcolor_kwargs)
    if show_xlabel:
        ax.set_xlabel(f"${labels[0]}$", fontsize=MATH_FONTSIZE)
    if show_ylabel:
        ax.set_ylabel(f"${labels[1]}$", fontsize=MATH_FONTSIZE)
    else:
        ax.set_yticklabels([])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=TICK_BINS))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=TICK_BINS))
    return im


def render_figure(problem, u_best, u_soup, u_ref, X_ref, title, figure_png, pool_size=2,
                  field_cmap=FIELD_CMAP, error_cmap=ERROR_CMAP, right=RIGHT, gain=False):
    """
    Best ingredient, soup and a third panel: the soup's absolute error against the reference
    or, with `gain=True`, the pointwise gain |u_best - u*| - |u_soup - u*| on a symmetric
    scale (positive where the soup is closer to the reference than the best ingredient).
    """

    x_vals = np.unique(X_ref[:, 0])
    t_vals = np.unique(X_ref[:, 1])
    nx_pts, nt_pts = len(x_vals), len(t_vals)

    n     = problem.n_outputs
    labels = problem.axis_labels

    # wspace is a fraction of the mean column width, so the gap is PANEL_GAP panel widths.
    width_ratios = [1, 1, SPACER, 1]
    wspace = PANEL_GAP * len(width_ratios) / sum(width_ratios)

    figure_height = n * PANEL_HEIGHT + (n - 1) * ROW_GAP + TOP_MARGIN + BOTTOM_MARGIN
    fig = plt.figure(figsize=(18, figure_height))
    grid = fig.add_gridspec(
        n, 4, width_ratios=width_ratios, wspace=wspace, hspace=ROW_GAP / PANEL_HEIGHT,
        top=1 - TOP_MARGIN / figure_height, bottom=BOTTOM_MARGIN / figure_height,
        left=LEFT, right=right,
    )

    for k in range(n):
        best_math, soup_math, error_math, best_error_math = component_math(problem, k)
        U_best  = u_best[:, k].reshape(nt_pts, nx_pts)
        U_soup  = u_soup[:, k].reshape(nt_pts, nx_pts)
        U_ref   = u_ref[:, k].reshape(nt_pts, nx_pts)
        abs_err = np.abs(U_soup - U_ref)

        ax_best  = fig.add_subplot(grid[k, 0])
        ax_soup  = fig.add_subplot(grid[k, 1])
        ax_error = fig.add_subplot(grid[k, 3])

        vmin = min(float(U_best.min()), float(U_soup.min()))
        vmax = max(float(U_best.max()), float(U_soup.max()))
        heatmap(ax_best, x_vals, t_vals, U_best, field_cmap, labels, vmin=vmin, vmax=vmax)
        im_field = heatmap(ax_soup, x_vals, t_vals, U_soup, field_cmap, labels,
                           show_xlabel=False, show_ylabel=False, vmin=vmin, vmax=vmax)
        if gain:
            gain_map = np.abs(U_best - U_ref) - abs_err
            half_range = float(np.abs(gain_map).max()) or 1.0
            im_error = heatmap(ax_error, x_vals, t_vals, gain_map, error_cmap, labels,
                               show_xlabel=False, show_ylabel=False, vmin=-half_range, vmax=half_range)
        else:
            im_error = heatmap(ax_error, x_vals, t_vals, abs_err, error_cmap, labels,
                               show_xlabel=False, show_ylabel=False)

        title_above(ax_best, [(f"${best_math}$", True)])
        title_above(ax_soup, [(f"${soup_math}$", True), ("  (", False), (f"$k={pool_size}$", True), (")", False)])
        third_math = f"{best_error_math} - {error_math}" if gain else error_math
        title_above(ax_error, [(f"${third_math}$", True)])

        add_colorbar(fig, im_field, ax_soup.inset_axes([1 + PANEL_GAP, 0.0, CBAR_WIDTH, 1.0]))
        add_colorbar(fig, im_error, ax_error.inset_axes([1 + PANEL_GAP, 0.0, CBAR_WIDTH, 1.0]))

    if title:
        fig.text(0.995, 0.995, title, ha="right", va="top", fontsize=TAG_FONTSIZE, color="dimgray")

    os.makedirs(os.path.dirname(figure_png), exist_ok=True)
    plt.savefig(figure_png, dpi=FIGURE_DPI)
    plt.close(fig)


def apply_style():
    plt.rcParams.update({
        "font.size": BASE_FONTSIZE,
        "axes.linewidth": AXES_LINEWIDTH,
        "xtick.major.width": AXES_LINEWIDTH,
        "ytick.major.width": AXES_LINEWIDTH,
        "xtick.major.size": TICK_LENGTH,
        "ytick.major.size": TICK_LENGTH,
    })


def build_problem(problem_key):
    """
    Instantiates the Cauchy problem exactly as the training pipeline did.
    """
    is_hc = issubclass(PROBLEMS[problem_key], CauchyProblemHC)
    problem = PROBLEMS[problem_key](
        num_domain=NUM_PDE_TRAINING,
        num_boundary=0 if is_hc else NUM_BC_TRAINING,
        num_initial=0 if is_hc else NUM_IC_TRAINING,
        num_test=NUM_TEST,
        train_distribution=SAMPLING_DISTRIBUTION,
    )
    return problem, is_hc


def figure_stem(problem_key, is_hc):
    return f"{'hc' if is_hc else 'sc'}_{problem_key[:-3] if is_hc else problem_key}"


if __name__ == "__main__":

    # For every problem at its reference architecture:
    #   - take the rank_physics #1/#2 anchor pair (the same one loss_barrier.py sweeps),
    #   - read theta_j back as Sign Re-Basin/weight matching aligned it,
    #   - build the best ingredient and the uniform k=2 soup from those state dicts,
    #   - predict both on the reference grid and draw the three panels.
    # ──────────────────────────────────────────────────────────────────────────────────

    apply_style()

    for problem_key, arch_key in problem_arch_pairs:

        if not arch_key.endswith(REFERENCE_ARCH_SUFFIX):
            continue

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

        pair = anchor_pair(TRAINING_REGIME, problem_key, arch_key, tag="SOUP_EXAMPLES")
        if pair is None:
            continue
        seed_i, seed_j, state_dict_i, state_dict_j = pair

        aligned_state_dict_j = aligned_partner(TRAINING_REGIME, problem_key, arch_key, seed_j)
        if aligned_state_dict_j is None:
            continue

        soup_maker = SoupMaker(
            problem=problem, layer_sizes=architecture, activation=ACTIVATION, initialiser=INITIALISER,
        )
        best_model = soup_maker.uniform_soup([state_dict_i], compiled=True)
        soup_model = soup_maker.uniform_soup([state_dict_i, aligned_state_dict_j], compiled=True)

        X_ref, u_ref = problem.ref_data()
        u_best = best_model.predict(X_ref)
        u_soup = soup_model.predict(X_ref)

        stem = f"{'hc' if is_hc else 'sc'}_{problem_key[:-3] if is_hc else problem_key}"
        figure_png = os.path.join(FIGURES_DIR, f"{stem}.png")
        render_figure(
            problem, u_best, u_soup, u_ref, X_ref,
            title=track_tag(problem_key, arch_key),
            figure_png=figure_png,
        )

        print(
            f"[SOUP_EXAMPLES] {TRAINING_REGIME}/{problem_key}/{arch_key} "
            f"seeds {seed_i},{seed_j}: "
            f"e_L2 best={l2_relative_error(u_ref, u_best):.3e} "
            f"soup={l2_relative_error(u_ref, u_soup):.3e} -> {figure_png}"
        )

    print(f"\nDone: soup examples written to {FIGURES_DIR}.")
