import os
os.environ["DDE_BACKEND"] = "pytorch"

import warnings

import numpy as np
import pandas as pd

from utilities.alignment_recovery import recover_signed_permutation, identity_stats
from utilities.persistence import (
    find_checkpoints, load_state_dict, load_ranking, load_ingredients, resolve_ingredient,
)
from configuration import file_names as fnames
from configuration import regimes
from configuration.experiments import (
    ALIGNMENT_IDENTITY, ALIGNMENT_IDENTITY_SUMMARY, LOSS_BARRIER,
)
from pipeline.experiments.best_average_vs_best_model import training_regimes, problem_arch_pairs
from pipeline.experiments.barrier_by_width import hidden_width
from pipeline.experiments.loss_barrier import ALIGNMENT_SOURCES
from pipeline.experiments.experiment_metrics import (
    acts_as_identity, identity_measures, sign_rebasin_margin,
)


# Routes and files definitions...

DATA_CSV = fnames.results_data_csv(ALIGNMENT_IDENTITY)
SUMMARY_CSV = fnames.results_data_csv(ALIGNMENT_IDENTITY_SUMMARY)

LOSS_BARRIER_CSV = fnames.results_data_csv(LOSS_BARRIER)

PAIR_KEYS = ["training_regime", "problem", "arch", "seed_i", "seed_j"]

SUMMARY_FIELDNAMES = [
    "grouping", "training_regime", "soup_regime", "matching_type", "width",
    "n_transforms", "pct_identity_direct", "n_pairs_proxy", "pct_acts_as_identity_proxy",
    "median_frac_units_fixed", "median_frac_signs_flipped",
    "n_pairs", "pct_sign_wins", "median_delta_decades", "n_exact_ties", "n_excluded_nonpositive",
]


# Helpers...

def recovery_rows(training_regime, problem_key, arch_key):
    """
    Recovers every element the cooking scripts applied for one configuration.

    The original checkpoints are resolved exactly as pipeline/cooking/git_rebasin.py resolves them,
    since the recovery is only exact against the very file the alignment ran on.

    Returns:
        A list of rows, one per (soup_regime, matching_type, ranking_criterion, seed).
    """
    ranked_rows = load_ranking(training_regime, problem_key, arch_key)
    if len(ranked_rows) < 2:
        warnings.warn(
            f"[ALIGNMENT_IDENTITY] Fewer than 2 ranked seeds for "
            f"{training_regime}/{problem_key}/{arch_key} in outputs/ingredients/ranking.csv; skipping."
        )
        return []

    by_physics = sorted(ranked_rows, key=lambda row: row["rank_physics"])
    by_l2 = sorted(ranked_rows, key=lambda row: row["rank_l2"])

    seed_to_ingredient = {
        row["seed"]: row["ingredient"] for row in load_ingredients(training_regime, problem_key, arch_key)
    }

    seeds = []
    model_paths = []
    for row in ranked_rows:
        seeds.append(row["seed"])
        model_paths.append(
            resolve_ingredient(
                training_regime, problem_key, arch_key, seed_to_ingredient[row["seed"]]
            )["ckpt_path"]
        )

    originals = {}
    for seed, checkpoint in zip(seeds, find_checkpoints(model_paths)):
        originals[seed] = load_state_dict(checkpoint)

    width = hidden_width(arch_key)

    rows = []
    for criterion, ranking in (
        (regimes.RANKING_CRITERION_PHYSICS, by_physics),
        (regimes.RANKING_CRITERION_L2, by_l2),
    ):
        seed_anchor = ranking[0]["seed"]

        for soup_regime, aligned_dir_fn, warn_script in ALIGNMENT_SOURCES:
            for matching_type in regimes.MATCHING_TYPE_ORDER:
                aligned_dir = aligned_dir_fn(training_regime, problem_key, arch_key, matching_type)

                for row in ranking:
                    seed = row["seed"]
                    aligned_path = fnames.aligned_ckpt(aligned_dir, criterion, seed)
                    if not os.path.isfile(aligned_path):
                        warnings.warn(
                            f"[ALIGNMENT_IDENTITY] No aligned checkpoint at {aligned_path}; "
                            f"run pipeline/{warn_script} for "
                            f"{training_regime}/{problem_key}/{arch_key} first. Skipping."
                        )
                        continue

                    layers, status, n_ambiguous = recover_signed_permutation(
                        originals[seed], load_state_dict(aligned_path)
                    )
                    if status != "exact":
                        print(
                            f"[ALIGNMENT_IDENTITY] {training_regime}/{problem_key}/{arch_key} "
                            f"{soup_regime}/{matching_type} criterion={criterion} seed={seed}: "
                            f"recovery status={status}."
                        )

                    stats = identity_stats(layers)
                    measures = identity_measures(
                        stats["units_fixed"], stats["signs_flipped"], stats["units_total"]
                    )

                    rows.append({
                        "training_regime": training_regime,
                        "problem": problem_key,
                        "arch": arch_key,
                        "soup_regime": soup_regime,
                        "matching_type": matching_type,
                        "ranking_criterion": criterion,
                        "seed_anchor": seed_anchor,
                        "seed": seed,
                        "is_anchor": seed == seed_anchor,
                        "width": width,
                        "n_hidden_layers": len(layers),
                        "units_total": stats["units_total"],
                        "units_fixed": stats["units_fixed"],
                        "frac_units_fixed": measures["frac_units_fixed"],
                        "signs_flipped": stats["signs_flipped"],
                        "frac_signs_flipped": measures["frac_signs_flipped"],
                        "is_identity": measures["is_identity"],
                        "units_fixed_by_layer": ", ".join(str(n) for n in stats["units_fixed_by_layer"]),
                        "signs_flipped_by_layer": ", ".join(str(n) for n in stats["signs_flipped_by_layer"]),
                        "n_ambiguous": n_ambiguous,
                        "recovery_status": status,
                    })

    return rows


def proxy_identity_rates(barrier_csv):
    """
    The barrier proxy this experiment replaces: per (training_regime, soup_regime, matching_type),
    how often aligning left the anchor pair barrier exactly where it was, i.e. how often the
    transformation acted as the identity on the segment.

    Returns:
        A dict keyed by (training_regime, soup_regime, matching_type), holding (n_pairs, percent).
    """
    curves = pd.read_csv(barrier_csv, keep_default_na=False)
    naive = curves[
        curves["soup_regime"] == regimes.SOUP_REGIME_NAIVE
    ].set_index(PAIR_KEYS)["barrier_frankle"]

    rates = {}
    aligned_curves = curves[curves["soup_regime"] != regimes.SOUP_REGIME_NAIVE]
    for combination, group in aligned_curves.groupby(["training_regime", "soup_regime", "matching_type"]):
        aligned = group.set_index(PAIR_KEYS)["barrier_frankle"]
        joined = pd.concat({"naive": naive, "aligned": aligned}, axis=1).dropna()
        inert = acts_as_identity(joined["aligned"], joined["naive"])
        rates[combination] = (len(joined), 100.0 * float(inert.mean()))

    return rates


def identity_rate_rows(transforms, proxy_rates):
    """
    The body table block: the exact identity rate beside the proxy rate, per
    (training_regime, soup_regime, matching_type).
    """
    rows = []
    for training_regime in training_regimes:
        for soup_regime, _, _ in ALIGNMENT_SOURCES:
            for matching_type in regimes.MATCHING_TYPE_ORDER:
                cell = transforms[
                    (transforms["training_regime"] == training_regime)
                    & (transforms["soup_regime"] == soup_regime)
                    & (transforms["matching_type"] == matching_type)
                ]
                if cell.empty:
                    continue

                n_pairs_proxy, pct_proxy = proxy_rates.get(
                    (training_regime, soup_regime, matching_type), (0, np.nan)
                )
                rows.append({
                    "grouping": "identity_rate",
                    "training_regime": training_regime,
                    "soup_regime": soup_regime,
                    "matching_type": matching_type,
                    "n_transforms": len(cell),
                    "pct_identity_direct": 100.0 * float(cell["is_identity"].mean()),
                    "n_pairs_proxy": n_pairs_proxy,
                    "pct_acts_as_identity_proxy": pct_proxy,
                    "median_frac_units_fixed": float(cell["frac_units_fixed"].median()),
                    "median_frac_signs_flipped": float(cell["frac_signs_flipped"].median()),
                })

    return rows


def by_width_rows(transforms):
    """
    The same reduction resolved by hidden width, the axis the linear mode connectivity conjecture
    is stated on (A1 to A4 is 64 to 512 at a fixed depth of 4). Prose material, not a table.
    """
    rows = []
    for training_regime in training_regimes:
        for soup_regime, _, _ in ALIGNMENT_SOURCES:
            for matching_type in regimes.MATCHING_TYPE_ORDER:
                cell = transforms[
                    (transforms["training_regime"] == training_regime)
                    & (transforms["soup_regime"] == soup_regime)
                    & (transforms["matching_type"] == matching_type)
                ]
                for width in sorted(cell["width"].unique()):
                    block = cell[cell["width"] == width]
                    rows.append({
                        "grouping": "by_width",
                        "training_regime": training_regime,
                        "soup_regime": soup_regime,
                        "matching_type": matching_type,
                        "width": int(width),
                        "n_transforms": len(block),
                        "pct_identity_direct": 100.0 * float(block["is_identity"].mean()),
                        "median_frac_units_fixed": float(block["frac_units_fixed"].median()),
                        "median_frac_signs_flipped": float(block["frac_signs_flipped"].median()),
                    })

    return rows


def sign_vs_git_rows(barrier_csv):
    """
    The paired comparison of the appendix table: same configuration, same pair of seeds, same
    matching criterion, the only difference being whether the odd symmetry of tanh is quotiented.
    A positive `median_delta_decades` means Sign Re-Basin left the lower barrier.

    Pairs already connected under either method (barrier <= 0) are excluded, since the ratio of
    barriers is only defined on positive ones.
    """
    curves = pd.read_csv(barrier_csv, keep_default_na=False)

    rows = []
    for training_regime in training_regimes:
        for matching_type in regimes.MATCHING_TYPE_ORDER:
            selection = curves[
                (curves["training_regime"] == training_regime)
                & (curves["matching_type"] == matching_type)
            ]
            git = selection[
                selection["soup_regime"] == regimes.SOUP_REGIME_GITREBASIN
            ].set_index(PAIR_KEYS)["barrier_frankle"]
            sign = selection[
                selection["soup_regime"] == regimes.SOUP_REGIME_SIGNREBASIN
            ].set_index(PAIR_KEYS)["barrier_frankle"]

            joined = pd.concat({"git": git, "sign": sign}, axis=1).dropna()
            positive = joined[(joined["git"] > 0) & (joined["sign"] > 0)]
            if positive.empty:
                continue

            delta = sign_rebasin_margin(positive["git"], positive["sign"])
            rows.append({
                "grouping": "sign_vs_git",
                "training_regime": training_regime,
                "matching_type": matching_type,
                "n_pairs": len(positive),
                "pct_sign_wins": 100.0 * float(np.mean(delta > 0)),
                "median_delta_decades": float(np.median(delta)),
                "n_exact_ties": int((positive["git"] == positive["sign"]).sum()),
                "n_excluded_nonpositive": len(joined) - len(positive),
            })

    return rows


if __name__ == "__main__":

    # Step (1): recovering every transformation the cooking scripts applied, if not cached yet
    #   - One row per aligned checkpoint on disk, i.e. per
    #     (training_regime, problem, arch, soup_regime, matching_type, ranking_criterion, seed).
    #   - The aligned copy of the anchor is the anchor itself, so its row is the identity by
    #     construction and carries `is_anchor` to keep it out of the aggregates.
    #────────────────────────────────────────────────────────────────────────────────────────────

    if not os.path.isfile(DATA_CSV):
        measure_rows = []

        for training_regime in training_regimes:
            for problem_key, arch_key in problem_arch_pairs:
                rows = recovery_rows(training_regime, problem_key, arch_key)
                measure_rows.extend(rows)
                print(
                    f"[ALIGNMENT_IDENTITY] {training_regime}/{problem_key}/{arch_key}: "
                    f"recovered {len(rows)} transformations."
                )

        os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
        pd.DataFrame(measure_rows).to_csv(DATA_CSV, index=False)


    # Step (2): reading the cache back, and the barrier proxy it is contrasted against
    #────────────────────────────────────────────────────────────────────────────────────────────

    assert os.path.isfile(LOSS_BARRIER_CSV), (
        f"{LOSS_BARRIER_CSV} not found; run pipeline/experiments/loss_barrier.py first, since the "
        f"proxy column is read back from its cached sweep."
    )

    measures = pd.read_csv(DATA_CSV, keep_default_na=False)
    mismatches = measures[measures["recovery_status"] != "exact"]
    if not mismatches.empty:
        print(f"[ALIGNMENT_IDENTITY] {len(mismatches)} transformation(s) did not recover exactly.")

    transforms = measures[~measures["is_anchor"]]
    proxy_rates = proxy_identity_rates(LOSS_BARRIER_CSV)


    # Step (3): the three summary blocks
    #────────────────────────────────────────────────────────────────────────────────────────────

    summary_rows = []
    summary_rows.extend(identity_rate_rows(transforms, proxy_rates))
    summary_rows.extend(by_width_rows(transforms))
    summary_rows.extend(sign_vs_git_rows(LOSS_BARRIER_CSV))

    summary = pd.DataFrame(summary_rows)
    for field in SUMMARY_FIELDNAMES:
        if field not in summary.columns:
            summary[field] = np.nan
    summary = summary[SUMMARY_FIELDNAMES]


    # Step (4): alignment_identity_summary.csv
    #────────────────────────────────────────────────────────────────────────────────────────────

    os.makedirs(os.path.dirname(SUMMARY_CSV), exist_ok=True)
    summary.to_csv(SUMMARY_CSV, index=False)

    n_anchors = int(measures["is_anchor"].sum())
    print(
        f"[ALIGNMENT_IDENTITY] {len(measures)} transformations recovered "
        f"({n_anchors} anchors excluded from the aggregates)."
    )
    for grouping in ("identity_rate", "sign_vs_git"):
        block = summary[summary["grouping"] == grouping].dropna(axis=1, how="all")
        print(f"\n[ALIGNMENT_IDENTITY] {grouping}")
        print(block.to_string(index=False))
    print(f"\n[ALIGNMENT_IDENTITY] Wrote {len(summary)} summary rows -> {SUMMARY_CSV}")
