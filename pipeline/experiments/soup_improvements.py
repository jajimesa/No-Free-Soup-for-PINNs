import os
os.environ["DDE_BACKEND"] = "pytorch"

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import libraries.deepxde as dde

from utilities.soup_maker import SoupMaker
from utilities.evaluation import l2_relative_error
from utilities.persistence import load_state_dict
from configuration import file_names as fnames
from configuration import regimes
from configuration.architectures import ARCHITECTURES
from configuration.experiments import SOUP_IMPROVEMENTS, BEST_AVERAGE_VS_BEST_MODEL, DEGENERATE_PROBLEMS
from configuration.hyperparameters import ACTIVATION, INITIALISER
from configuration.determinism import GLOBAL_RNG_SEED

dde.config.set_random_seed(GLOBAL_RNG_SEED)

from pipeline.experiments.soup_examples import (
    apply_style, build_problem, figure_stem, render_figure, track_tag, RIGHT,
)


# Routes and files definitions...

SOURCE_CSV = fnames.results_data_csv(BEST_AVERAGE_VS_BEST_MODEL)
RANKING_CSV = fnames.ranking_csv(fnames.INGREDIENTS_ROOT)
DATA_CSV = fnames.results_data_csv(SOUP_IMPROVEMENTS)
FIGURES_DIR = os.path.join(fnames.RESULTS_FIGURES_ROOT, SOUP_IMPROVEMENTS)

RANKING_CRITERION = regimes.RANKING_CRITERION_PHYSICS
SOUP_TYPE = regimes.SOUP_TYPE_UNIFORM

# Fields keep soup_examples.py's palette; what sets these figures apart is the third panel,
# which shows where the soup gains, |u_best - u*| - |u_soup - u*|, on a diverging scale centred
# at zero: green where the soup is closer to the reference, magenta where the ingredient is.
GAIN_CMAP = "PiYG"

# The gain colorbar carries wider labels (signed, small) than soup_examples.RIGHT leaves room for.
FIGURE_RIGHT = 0.900
assert FIGURE_RIGHT <= RIGHT

# Tolerance, relative, when checking a rebuilt model against the error the table scored.
L2_RTOL = 1e-3

# Persisted soup checkpoint stem per (soup_regime, matching_type), as pipeline/cooking writes them.
SOUP_STEMS = {
    (regimes.SOUP_REGIME_NAIVE, ""): fnames.NAIVE_SOUP_STEM,
    (regimes.SOUP_REGIME_GITREBASIN, regimes.WEIGHT_MATCHING): fnames.GITREBASIN_WM_SOUP_STEM,
    (regimes.SOUP_REGIME_GITREBASIN, regimes.ACTIVATION_MATCHING): fnames.GITREBASIN_AM_SOUP_STEM,
    (regimes.SOUP_REGIME_SIGNREBASIN, regimes.WEIGHT_MATCHING): fnames.SIGNREBASIN_WM_SOUP_STEM,
    (regimes.SOUP_REGIME_SIGNREBASIN, regimes.ACTIVATION_MATCHING): fnames.SIGNREBASIN_AM_SOUP_STEM,
}


# Helpers...

def persisted_soup_ckpt(training_regime, soup_regime, matching_type, problem_key, arch_key, k):
    """
    Path of the uniform, physics-ranked soup of the first k ingredients as pipeline/cooking saved it.
    """
    if soup_regime == regimes.SOUP_REGIME_NAIVE:
        soup_dir = fnames.soups_dir(training_regime, problem_key, arch_key, soup_regime, SOUP_TYPE)
    elif soup_regime == regimes.SOUP_REGIME_GITREBASIN:
        soup_dir = fnames.git_rebasin_soups_dir(training_regime, problem_key, arch_key, SOUP_TYPE, matching_type)
    elif soup_regime == regimes.SOUP_REGIME_SIGNREBASIN:
        soup_dir = fnames.sign_rebasin_soups_dir(training_regime, problem_key, arch_key, SOUP_TYPE, matching_type)
    else:
        raise ValueError(f"Unexpected soup regime {soup_regime!r}")
    stem = SOUP_STEMS[(soup_regime, matching_type)]
    name = fnames.soup_name(stem, fnames.sweep_tag(SOUP_TYPE, RANKING_CRITERION, k))
    return fnames.soup_ckpt(soup_dir, name)


def improving_soups():
    """
    Rows of best_average_vs_best_model.csv whose best soup has a lower relative L2 error than
    the top-ranked ingredient (y < 0), sorted by problem, architecture and training regime.
    """
    results = pd.read_csv(SOURCE_CSV, keep_default_na=False)
    winners = results[(results["rectangle"] == "soup") & (results["y"].astype(float) < 0)].copy()
    assert (winners["winner_soup_type"] == SOUP_TYPE).all(), (
        "An improving soup is greedy; persisted_soup_ckpt only resolves uniform soups."
    )
    regime_rank = {regime: i for i, regime in enumerate(regimes.TRAINING_REGIME_ORDER)}
    winners["regime_rank"] = winners["training_regime"].map(regime_rank)
    return winners.sort_values(["problem", "arch", "regime_rank"]).drop(columns=["regime_rank"])


def pool_references(ranking, training_regime, problem_key, arch_key):
    """
    The two single-ingredient references of one pool: the top-ranked ingredient (rank_physics
    #1, what a practitioner keeps) and the oracle one (lowest relative L2 error in the pool).
    """
    pool = ranking[
        (ranking["training_regime"] == training_regime)
        & (ranking["problem"] == problem_key)
        & (ranking["arch"] == arch_key)
    ]
    top = pool.loc[pool["rank_physics"].idxmin()]
    oracle = pool.loc[pool["l2_relative_error"].idxmin()]
    return top, oracle


if __name__ == "__main__":

    # For every configuration whose best soup beats the top-ranked ingredient:
    #   - rebuild the top-ranked ingredient (k=1 of the naive sweep) and the winning soup from
    #     the checkpoints pipeline/cooking persisted, and check both against the scored errors,
    #   - draw them as soup_examples.py does, with the gain over the ingredient as third panel,
    #   - record the row, with both references (top-ranked and oracle), in soup_improvements.csv.
    # ──────────────────────────────────────────────────────────────────────────────────────────

    apply_style()
    ranking = pd.read_csv(RANKING_CSV)
    rows = []

    for _, row in improving_soups().iterrows():
        training_regime, problem_key, arch_key = row["training_regime"], row["problem"], row["arch"]
        soup_regime, matching_type = row["winner_soup_regime"], row["winner_matching_type"]
        k = int(row["winner_k_sweep"])

        problem, is_hc = build_problem(problem_key)
        soup_maker = SoupMaker(
            problem=problem, layer_sizes=ARCHITECTURES[arch_key], activation=ACTIVATION, initialiser=INITIALISER,
        )

        best_ckpt = persisted_soup_ckpt(training_regime, regimes.SOUP_REGIME_NAIVE, "", problem_key, arch_key, 1)
        soup_ckpt = persisted_soup_ckpt(training_regime, soup_regime, matching_type, problem_key, arch_key, k)
        best_model = soup_maker.uniform_soup([load_state_dict(best_ckpt)], compiled=True)
        soup_model = soup_maker.uniform_soup([load_state_dict(soup_ckpt)], compiled=True)

        X_ref, u_ref = problem.ref_data()
        u_best = best_model.predict(X_ref)
        u_soup = soup_model.predict(X_ref)
        l2_best, l2_soup = l2_relative_error(u_ref, u_best), l2_relative_error(u_ref, u_soup)

        # The figure must show the very models the table scored.
        assert np.isclose(l2_best, float(row["l2_best_individual"]), rtol=L2_RTOL), (l2_best, row["l2_best_individual"])
        assert np.isclose(l2_soup, float(row["l2_winner"]), rtol=L2_RTOL), (l2_soup, row["l2_winner"])

        top, oracle = pool_references(ranking, training_regime, problem_key, arch_key)
        assert str(row["winner_seeds"]).split(", ")[0] == str(int(top["seed"])), (row["winner_seeds"], top["seed"])

        figure_png = os.path.join(FIGURES_DIR, f"{training_regime}_{figure_stem(problem_key, is_hc)}_{arch_key}.png")
        render_figure(
            problem, u_best, u_soup, u_ref, X_ref,
            title=track_tag(problem_key, arch_key, training_regime, soup_regime, SOUP_TYPE, matching_type),
            figure_png=figure_png, pool_size=k,
            error_cmap=GAIN_CMAP, right=FIGURE_RIGHT, gain=True,
        )

        rows.append({
            "training_regime": training_regime,
            "problem": problem_key,
            "arch": arch_key,
            "width": ARCHITECTURES[arch_key][1],
            "constraint": "hard" if is_hc else "soft",
            "degenerate": problem_key in DEGENERATE_PROBLEMS,
            "soup_regime": soup_regime,
            "matching_type": matching_type,
            "soup_type": SOUP_TYPE,
            "k": k,
            "seeds": row["winner_seeds"],
            "seed_top": int(top["seed"]),
            "seed_oracle": int(oracle["seed"]),
            "l2_top": float(top["l2_relative_error"]),
            "l2_oracle": float(oracle["l2_relative_error"]),
            "l2_soup": l2_soup,
            "log10_vs_top": float(np.log10(l2_soup / top["l2_relative_error"])),
            "log10_vs_oracle": float(np.log10(l2_soup / oracle["l2_relative_error"])),
        })
        print(
            f"[SOUP_IMPROVEMENTS] {training_regime}/{soup_regime}/{matching_type or '-'}/{problem_key}/{arch_key} "
            f"k={k}: e_L2 top={top['l2_relative_error']:.3e} oracle={oracle['l2_relative_error']:.3e} "
            f"soup={l2_soup:.3e} -> {figure_png}"
        )

    os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
    pd.DataFrame(rows).to_csv(DATA_CSV, index=False)
    print(f"\nDone: {len(rows)} improving soups -> {DATA_CSV}, figures in {FIGURES_DIR}.")
