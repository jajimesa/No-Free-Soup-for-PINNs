import os

from configuration.regimes import (
    TRAINING_REGIME_INDEPENDENT, TRAINING_REGIME_EARLY, TRAINING_REGIME_LATE, SOUP_REGIME_GITREBASIN,
    SOUP_REGIME_SIGNREBASIN,
    check_training_regime, check_soup_regime, check_soup_type, check_matching_type,
)

# Internal building blocks.
_CKPT_EXT  = ".pt"
_JSON_EXT  = ".json"
_NPZ_EXT   = ".npz"
_LR_DIR_FMT   = "lr_{:.3e}"
_SEED_DIR_FMT = "seed_{}"
PARENT_DIR_NAME = "parent"
_BEST_STEM     = "best"
_BEST_STEM_FMT = "best_{}"
_SOUP_STEM_FMT = "soup_{}"
_RAR_PLOTS_DIR_NAME = "rar_plots"

CKPT_DIR_NAME      = "ckpt"
SNAPSHOTS_DIR_NAME = "snapshots"
DONE_MARKER_NAME   = ".done"

# Opaque token: passed as-is to APIs that append their own extension.
LBFGS_TAG = "lbfgs"

# Soup/ensemble name stems (see `soup_name`).
NAIVE_SOUP_STEM       = "naive"
ENSEMBLE_STEM         = "ensemble"
GITREBASIN_AM_SOUP_STEM = "git_rebasin_am"
GITREBASIN_WM_SOUP_STEM = "git_rebasin_wm"
SIGNREBASIN_AM_SOUP_STEM = "sign_rebasin_am"
SIGNREBASIN_WM_SOUP_STEM = "sign_rebasin_wm"

# Evaluation point grids.
RANKING_GRID       = "ranking"
GREEDY_GRID        = "greedy"
TASTING_GRID       = "tasting"
ACTIVATION_GRID    = "activation"
CERTIFICATION_GRID = "certification"

RANKING_CSV_NAME        = "ranking.csv"
SOUPS_CSV_NAME          = "soups.csv"
GREEDY_HISTORY_CSV_NAME = "greedy_history.csv"
INGREDIENTS_CSV_NAME    = "ingredients.csv"
QUALITY_CSV_NAME        = "quality.csv"

# Roots.
OUTPUTS_ROOT     = "./outputs"
SOUPS_ROOT       = os.path.join(OUTPUTS_ROOT, "soups")
INGREDIENTS_ROOT = os.path.join(OUTPUTS_ROOT, "ingredients")
RESULTS_ROOT     = os.path.join(OUTPUTS_ROOT, "results")
RESULTS_DATA_ROOT    = os.path.join(RESULTS_ROOT, "data")
RESULTS_FIGURES_ROOT = os.path.join(RESULTS_ROOT, "figures")
RESULTS_TABLES_ROOT  = os.path.join(RESULTS_ROOT, "tables")

# Evaluation grids.
GRIDS_ROOT               = "./grids"
RANKING_GRIDS_ROOT       = os.path.join(GRIDS_ROOT, RANKING_GRID)
GREEDY_GRIDS_ROOT        = os.path.join(GRIDS_ROOT, GREEDY_GRID)
TASTING_GRIDS_ROOT       = os.path.join(GRIDS_ROOT, TASTING_GRID)
ACTIVATION_GRIDS_ROOT    = os.path.join(GRIDS_ROOT, ACTIVATION_GRID)
CERTIFICATION_GRIDS_ROOT = os.path.join(GRIDS_ROOT, CERTIFICATION_GRID)

# Regime tree roots.
SOUPS_REGIMES_ROOT = os.path.join(SOUPS_ROOT, "regimes")

# Parent attempts root: training-regime neutral, shared by early and late.
INGREDIENTS_PARENT_ROOT = os.path.join(INGREDIENTS_ROOT, PARENT_DIR_NAME)

# Directory structure.
def ingredients_dir(training_regime, problem, arch):
    check_training_regime(training_regime)
    return os.path.join(INGREDIENTS_ROOT, training_regime, problem, arch)

def early_ingredients_dir(problem, arch):
    return ingredients_dir(TRAINING_REGIME_EARLY, problem, arch)

def late_ingredients_dir(problem, arch):
    return ingredients_dir(TRAINING_REGIME_LATE, problem, arch)

def independent_ingredients_dir(problem, arch):
    return ingredients_dir(TRAINING_REGIME_INDEPENDENT, problem, arch)

def parent_ingredients_dir(problem, arch):
    return os.path.join(INGREDIENTS_PARENT_ROOT, problem, arch)

def lr_dir(path, lr):
    return os.path.join(path, _LR_DIR_FMT.format(lr))

def seed_dir(path, seed):
    return os.path.join(path, _SEED_DIR_FMT.format(seed))

def ckpt_dir(path):
    return os.path.join(path, CKPT_DIR_NAME)

def snapshot_dir(path, tag):
    return os.path.join(path, SNAPSHOTS_DIR_NAME, tag)

def rar_plots_dir(path):
    return os.path.join(path, _RAR_PLOTS_DIR_NAME)

def soups_dir(training_regime, problem, arch, soup_regime, soup_type):
    check_training_regime(training_regime)
    check_soup_regime(soup_regime)
    check_soup_type(soup_type)
    return os.path.join(SOUPS_REGIMES_ROOT, training_regime, soup_regime, soup_type, problem, arch)

def git_rebasin_soups_dir(training_regime, problem, arch, soup_type, alignment):
    check_training_regime(training_regime)
    check_soup_type(soup_type)
    check_matching_type(alignment)
    return os.path.join(
        SOUPS_REGIMES_ROOT, training_regime, SOUP_REGIME_GITREBASIN, soup_type, alignment, problem, arch,
    )

def sign_rebasin_soups_dir(training_regime, problem, arch, soup_type, alignment):
    check_training_regime(training_regime)
    check_soup_type(soup_type)
    check_matching_type(alignment)
    return os.path.join(
        SOUPS_REGIMES_ROOT, training_regime, SOUP_REGIME_SIGNREBASIN, soup_type, alignment, problem, arch,
    )

def git_rebasin_aligned_dir(training_regime, problem, arch, alignment):
    check_training_regime(training_regime)
    check_matching_type(alignment)
    return os.path.join(
        SOUPS_REGIMES_ROOT, training_regime, SOUP_REGIME_GITREBASIN, "aligned", alignment, problem, arch,
    )

def sign_rebasin_aligned_dir(training_regime, problem, arch, alignment):
    check_training_regime(training_regime)
    check_matching_type(alignment)
    return os.path.join(
        SOUPS_REGIMES_ROOT, training_regime, SOUP_REGIME_SIGNREBASIN, "aligned", alignment, problem, arch,
    )

def aligned_ckpt(path, criterion, seed):
    return os.path.join(path, f"aligned_{criterion}_seed_{seed}.pt")

def done_marker(path):
    return os.path.join(path, DONE_MARKER_NAME)

def trace_npz(path):
    return os.path.join(path, "trace.npz")


# Checkpoints.
def best_ckpt(path, tag=None):
    stem = _BEST_STEM_FMT.format(tag) if tag else _BEST_STEM
    return os.path.join(path, stem + _CKPT_EXT)

def best_lbfgs_ckpt(path):
    return best_ckpt(path, LBFGS_TAG)

def adam_ckpt(path):
    return os.path.join(path, "adam" + _CKPT_EXT)

def snapshot_ckpt(path):
    return os.path.join(path, "snapshot" + _CKPT_EXT)

def best_provenance_json(path, tag=None):
    stem = _BEST_STEM_FMT.format(tag) if tag else _BEST_STEM
    return os.path.join(path, stem + _JSON_EXT)

def best_ckpt_glob(path):
    return os.path.join(path, _BEST_STEM_FMT.format("*") + _CKPT_EXT)

def any_ckpt_glob(path):
    return os.path.join(path, "*" + _CKPT_EXT)

def soup_ckpt(path, name):
    return os.path.join(path, _SOUP_STEM_FMT.format(name) + _CKPT_EXT)

def greedy_history_json(path, name):
    return os.path.join(path, f"{name}_history{_JSON_EXT}")

def seed_list(seeds):
    return ", ".join(str(s) for s in seeds)

def soup_name(stem, tag):
    return f"{stem}_{tag}"

def k_tag(k):
    return f"k={k}"

def sweep_tag(soup_type, criterion, k):
    return f"{soup_type}_{criterion}_{k_tag(k)}"


# Evaluation grids (utilities/grids.py) and the ranking table.
def grid_npz(path, problem):
    return os.path.join(path, problem + _NPZ_EXT)

def ranking_csv(path):
    return os.path.join(path, RANKING_CSV_NAME)

def soups_csv(path):
    return os.path.join(path, SOUPS_CSV_NAME)

def greedy_history_csv(path):
    return os.path.join(path, GREEDY_HISTORY_CSV_NAME)

def ingredients_csv(path):
    return os.path.join(path, INGREDIENTS_CSV_NAME)

def quality_csv(path):
    return os.path.join(path, QUALITY_CSV_NAME)


# pipeline/experiments/ (outputs/results/{data,figures}).
def results_data_csv(name):
    return os.path.join(RESULTS_DATA_ROOT, f"{name}.csv")

def results_figure_png(name, suffix=""):
    return os.path.join(RESULTS_FIGURES_ROOT, f"{name}{suffix}.png")

def results_table_tex(name):
    return os.path.join(RESULTS_TABLES_ROOT, f"{name}.tex")


# TrainingArtifacts.save_*.
def loss_history_npz(path):
    return os.path.join(path, "loss_history.npz")

def loss_dat(path):
    return os.path.join(path, "loss.dat")

def loss_history_png(path):
    return os.path.join(path, "loss_history.png")

def solution_plot_png(path):
    return os.path.join(path, "solution_plot.png")

def train_dat(path):
    return os.path.join(path, "train.dat")

def test_dat(path):
    return os.path.join(path, "test.dat")

def best_state_png(path):
    return os.path.join(path, "best_state.png")

def rar_points_npz(path):
    return os.path.join(path, "rar_points.npz")

def train_points_npz(path):
    return os.path.join(path, "train_points.npz")

def config_json(path):
    return os.path.join(path, "config.json")
