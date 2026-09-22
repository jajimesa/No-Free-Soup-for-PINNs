import os
import warnings

import numpy as np
import pandas as pd

from configuration import file_names as fnames
from configuration.determinism import GLOBAL_RNG_SEED
from configuration.experiments import SCORE_FIDELITY, SCORE_FIDELITY_SUMMARY
from pipeline.experiments.best_average_vs_best_model import (
    ranking, training_regimes, problem_arch_pairs, GROUPINGS,
)
from pipeline.experiments.experiment_metrics import (
    kendall_pair_counts, kendall_tau_b, kendall_tau_b_denominator, stratified_kendall_tau,
)


# Routes and files definitions...

DATA_CSV = fnames.results_data_csv(SCORE_FIDELITY)
SUMMARY_CSV = fnames.results_data_csv(SCORE_FIDELITY_SUMMARY)

CONSTRAINT_OF = GROUPINGS["constraint"]["group_of"]
CONSTRAINT_ORDER = GROUPINGS["constraint"]["row_order"]

GROUPING_ALL = "all"
GROUPING_REGIME = "training_regime"
GROUPING_CONSTRAINT = "constraint"
GROUPING_DIAGNOSTIC = "diagnostic"

POOLED_GROUP = "pooled_across_configurations"

SIGNIFICANCE_LEVEL = 0.05
BOOTSTRAP_RESAMPLES = 10000
CI_PERCENTILES = (2.5, 97.5)

TAU_TOLERANCE = 1e-9               # agreement required against ranking.csv's stored tau


# Helpers...

def block_rows(training_regime, problem, arch):
    return ranking[
        (ranking["training_regime"] == training_regime)
        & (ranking["problem"] == problem)
        & (ranking["arch"] == arch)
    ]


def bootstrap_ci(counts_per_block, rng):
    """
    Percentile CI for the stratified tau, resampling whole configurations with replacement:
    the configurations are the independent units here, not the ingredients (ingredients inside
    one pool share a problem, an architecture and a training regime). Rebuilds the estimator
    as the ratio of the resampled sums, which is what `stratified_kendall_tau` computes.
    """
    n_blocks = len(counts_per_block)
    if n_blocks < 2:
        return float("nan"), float("nan")

    s_values, denominators = [], []
    for counts in counts_per_block:
        s_values.append(counts["concordant"] - counts["discordant"])
        denominators.append(kendall_tau_b_denominator(counts))
    s_values = np.asarray(s_values, dtype=float)
    denominators = np.asarray(denominators, dtype=float)

    indices = rng.integers(0, n_blocks, size=(BOOTSTRAP_RESAMPLES, n_blocks))
    resampled_tau = s_values[indices].sum(axis=1) / denominators[indices].sum(axis=1)

    low, high = np.percentile(resampled_tau, CI_PERCENTILES)
    return float(low), float(high)


def summary_record(grouping, group, blocks, rng):
    counts_per_block = []
    taus, p_values = [], []
    for block in blocks:
        counts_per_block.append(block["counts"])
        taus.append(block["kendall_tau"])
        p_values.append(block["kendall_p_value"])

    pooled = stratified_kendall_tau(counts_per_block)
    ci_low, ci_high = bootstrap_ci(counts_per_block, rng)

    taus = np.asarray(taus, dtype=float)
    p_values = np.asarray(p_values, dtype=float)
    n_significant = int((p_values < SIGNIFICANCE_LEVEL).sum())

    return {
        "grouping": grouping,
        "group": group,
        "n_blocks": pooled["n_blocks"],
        "n_ingredients": pooled["n_items"],
        "n_pairs": pooled["n_pairs"],
        "concordant": pooled["concordant"],
        "discordant": pooled["discordant"],
        "tie_score": pooled["tie_x"],
        "tie_l2": pooled["tie_y"],
        "kendall_tau": pooled["kendall_tau"],
        "ci_low": ci_low,
        "ci_high": ci_high,
        "s_statistic": pooled["s_statistic"],
        "z_statistic": pooled["z_statistic"],
        "p_value": pooled["p_value"],
        "tau_median": float(np.median(taus)),
        "tau_q1": float(np.percentile(taus, 25)),
        "tau_q3": float(np.percentile(taus, 75)),
        "n_significant_blocks": n_significant,
    }


def diagnostic_record(rng):
    """
    The same tau with the stratification switched off: one pool of every ingredient in the
    suite, scores and errors compared across problems and architectures. Recorded so the
    number that is NOT reported is on file next to the one that is.
    """
    counts = kendall_pair_counts(
        ranking["physics_score"].to_numpy(), ranking["l2_relative_error"].to_numpy(),
    )
    pooled = stratified_kendall_tau([counts])
    ci_low, ci_high = bootstrap_ci([counts], rng)

    return {
        "grouping": GROUPING_DIAGNOSTIC,
        "group": POOLED_GROUP,
        "n_blocks": pooled["n_blocks"],
        "n_ingredients": pooled["n_items"],
        "n_pairs": pooled["n_pairs"],
        "concordant": pooled["concordant"],
        "discordant": pooled["discordant"],
        "tie_score": pooled["tie_x"],
        "tie_l2": pooled["tie_y"],
        "kendall_tau": pooled["kendall_tau"],
        "ci_low": ci_low,
        "ci_high": ci_high,
        "s_statistic": pooled["s_statistic"],
        "z_statistic": pooled["z_statistic"],
        "p_value": pooled["p_value"],
        "tau_median": float("nan"),
        "tau_q1": float("nan"),
        "tau_q3": float("nan"),
        "n_significant_blocks": "",
    }


if __name__ == "__main__":

    # Step (1): one block per configuration (training_regime, problem, arch)
    #────────────────────────────────────────────────────────────────────────────────────────────

    blocks = []
    n_rows_used = 0

    for training_regime in training_regimes:
        for problem, arch in problem_arch_pairs:
            rows = block_rows(training_regime, problem, arch)
            if len(rows) < 2:
                warnings.warn(
                    f"[SCORE_FIDELITY] {training_regime}/{problem}/{arch}: "
                    f"{len(rows)} ingredient(s) in {fnames.ranking_csv(fnames.INGREDIENTS_ROOT)}; "
                    f"no pair to rank. Skipping."
                )
                continue

            counts = kendall_pair_counts(
                rows["physics_score"].to_numpy(), rows["l2_relative_error"].to_numpy(),
            )
            tau = kendall_tau_b(counts)

            stored_tau = float(rows.iloc[0]["kendall_tau"])
            if abs(tau - stored_tau) > TAU_TOLERANCE:
                warnings.warn(
                    f"[SCORE_FIDELITY] {training_regime}/{problem}/{arch}: recomputed tau "
                    f"{tau:.6f} disagrees with ranking.csv's {stored_tau:.6f}; "
                    f"ranking.csv is stale, re-run pipeline/training/ranking.py."
                )

            blocks.append({
                "training_regime": training_regime,
                "problem": problem,
                "arch": arch,
                "constraint": CONSTRAINT_OF[(problem, arch)],
                "counts": counts,
                "kendall_tau": tau,
                "kendall_p_value": float(rows.iloc[0]["kendall_p_value"]),
            })
            n_rows_used += len(rows)

    if n_rows_used != len(ranking):
        warnings.warn(
            f"[SCORE_FIDELITY] {n_rows_used} of {len(ranking)} ranking.csv rows entered the "
            f"tau; the quoted ingredient count must match what this script reports, not "
            f"ranking.csv's length."
        )


    # Step (2): the per-configuration table
    #────────────────────────────────────────────────────────────────────────────────────────────

    data_rows = []
    for block in blocks:
        counts = block["counts"]
        data_rows.append({
            "training_regime": block["training_regime"],
            "problem": block["problem"],
            "arch": block["arch"],
            "constraint": block["constraint"],
            "n_ingredients": counts["n"],
            "n_pairs": counts["n_pairs"],
            "concordant": counts["concordant"],
            "discordant": counts["discordant"],
            "tie_score": counts["tie_x"],
            "tie_l2": counts["tie_y"],
            "kendall_tau": block["kendall_tau"],
            "kendall_p_value": block["kendall_p_value"],
        })

    results = pd.DataFrame(data_rows)

    os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
    results.to_csv(DATA_CSV, index=False)

    # The null variance the stratified test uses assumes no ties; float scores and errors
    # never produce any, but the assumption is cheap to check rather than to assert.
    n_ties = int(results["tie_score"].sum() + results["tie_l2"].sum())
    if n_ties > 0:
        warnings.warn(
            f"[SCORE_FIDELITY] {n_ties} tied pair(s) found; the stratified test's null "
            f"variance (sum n(n-1)(2n+5)/18) has no tie correction, so its p-value is "
            f"approximate here."
        )


    # Step (3): the aggregates...
    #────────────────────────────────────────────────────────────────────────────────────────────

    rng = np.random.default_rng(GLOBAL_RNG_SEED)

    summary_rows = [summary_record(GROUPING_ALL, GROUPING_ALL, blocks, rng)]

    for training_regime in training_regimes:
        group_blocks = []
        for block in blocks:
            if block["training_regime"] == training_regime:
                group_blocks.append(block)
        if group_blocks:
            summary_rows.append(summary_record(GROUPING_REGIME, training_regime, group_blocks, rng))

    for constraint in CONSTRAINT_ORDER:
        group_blocks = []
        for block in blocks:
            if block["constraint"] == constraint:
                group_blocks.append(block)
        if group_blocks:
            summary_rows.append(summary_record(GROUPING_CONSTRAINT, constraint, group_blocks, rng))

    summary_rows.append(diagnostic_record(rng))

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SUMMARY_CSV, index=False)


    # Step (4): the quotable number...
    #────────────────────────────────────────────────────────────────────────────────────────────

    headline = summary.iloc[0]
    print(
        f"[SCORE_FIDELITY] Kendall tau = {headline['kendall_tau']:.3f} "
        f"(95% CI [{headline['ci_low']:.3f}, {headline['ci_high']:.3f}], "
        f"z = {headline['z_statistic']:.1f}, p = {headline['p_value']:.2e}) "
        f"across {headline['n_ingredients']} ingredients in {headline['n_blocks']} "
        f"configurations ({headline['n_pairs']} within-configuration pairs)"
    )
    print(
        f"[SCORE_FIDELITY] per-configuration tau: median {headline['tau_median']:.3f} "
        f"[IQR {headline['tau_q1']:.3f}, {headline['tau_q3']:.3f}], "
        f"{headline['n_significant_blocks']}/{headline['n_blocks']} with p < {SIGNIFICANCE_LEVEL}"
    )
    diagnostic = summary.iloc[-1]
    print(
        f"[SCORE_FIDELITY] unstratified (NOT reported): tau = "
        f"{diagnostic['kendall_tau']:.3f} over one pool of {diagnostic['n_ingredients']}"
    )
    print(f"[SCORE_FIDELITY] Wrote {DATA_CSV} and {SUMMARY_CSV}")
