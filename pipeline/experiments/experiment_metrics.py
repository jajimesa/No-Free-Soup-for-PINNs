import math

import numpy as np


EPS = 1e-30  # floor for the worse-endpoint reference, avoids division by (near) zero
IDENTITY_TOLERANCE = 1e-9  # mixed tolerance under which an alignment left the barrier untouched


def log10_score_ratio(score, score_best):
    """
    log_{10}( score / score_best ), the generic log-ratio arithmetic shared
    by every "how many orders of magnitude worse than a reference" metric
    in this module (see log10_error_ratio, loss_term_blowup):

        r = log_{10}( score / score_best )

    Positive => score is worse (larger) than the reference; negative =>
    score beats it; zero => a tie.

    Args:
        score: Value(s) being scored.
        score_best: Reference value(s), matched elementwise to `score`.
            Must be > 0.

    Returns:
        The scalar or array r described above.
    """
    if np.any(np.asarray(score_best) <= 0):
        raise ValueError("score_best must be > 0")
    return np.log10(np.asarray(score) / np.asarray(score_best))


def log10_error_ratio(l2_error, l2_error_best):
    """
    How many orders of magnitude worse a model is than the best individual
    model in the pool (the L2 oracle):

        y(u) = log_{10}( e_{L^2}(u) / e_{L^2}(u_best) )

    Positive => u is worse than the oracle; negative => u beats it; zero =>
    a tie. Delegates to `log10_score_ratio`; this wrapper exists only to
    name the L2-error use case.

    Args:
        l2_error: Relative L2 error(s) of the model(s) being scored.
        l2_error_best: Relative L2 error(s) of the pool's best individual
            model, matched elementwise to `l2_error`. Must be > 0.

    Returns:
        The scalar or array y(u) described above.
    """
    return log10_score_ratio(l2_error, l2_error_best)


def selection_gap(l2_score_pick, l2_oracle_pick):
    """
    How much worse, in orders of magnitude, the model a practitioner would actually keep
    (ranked first by the reference-free physics score) is than the best model the pool
    actually contained (ranked first by the L2 error itself):

        gap = log_{10}( e_{L^2}(u_score) / e_{L^2}(u_oracle) )

    u_oracle is, by definition, the pool's minimum L2 error, so e_{L^2}(u_score) >=
    e_{L^2}(u_oracle) always: gap is non-negative by construction. gap=0 means the score
    agreed with the oracle for that pool. Delegates to `log10_error_ratio`; this wrapper
    exists only to name the score-vs-oracle use case.

    Args:
        l2_score_pick: Relative L2 error of the ingredient the physics score ranks first.
        l2_oracle_pick: Relative L2 error of the ingredient the L2 error itself ranks first
            (the pool minimum). Must be > 0.

    Returns:
        The scalar or array gap described above.
    """
    return log10_error_ratio(l2_score_pick, l2_oracle_pick)


def loss_barrier_frankle(losses, loss_i, loss_j):
    """
    The loss barrier (Frankle et al., 2020):

        B(theta_i,theta_j) = sup_alpha [ L(theta(alpha)) - max(L(theta_i),L(theta_j)) ]

    How far the worst point along the linear interpolation path
    theta(alpha) = alpha*theta_i + (1-alpha)*theta_j rises above the *worse*
    of its two endpoints. B<=0 (up to how coarse the alpha sweep is) signals
    linear mode connectivity: the path never leaves the level set the two
    endpoints already sit in.


    Args:
        losses: L(theta(alpha)) at every swept alpha (see
            pipeline/experiments/loss_barrier.py).
        loss_i, loss_j: L(theta_i), L(theta_j).
    Returns:
        The scalar B described above; <=0 iff the path is linearly connected.
    """
    worst_endpoint = max(loss_i, loss_j)
    return float(np.max(np.asarray(losses) - worst_endpoint))


def error_barrier_frankle(l2_errors, l2_error_i, l2_error_j):
    """
    The Frankle barrier (see `loss_barrier_frankle`) applied to the relative L2 error
    curve along the interpolation path instead of to the loss:

        B_error(theta_i,theta_j) = sup_alpha [ e_L2(theta(alpha)) - max(e_L2(theta_i),e_L2(theta_j)) ]

    Same functional as `loss_barrier_frankle`, only the input curve is e_{L^2}(theta(alpha))
    instead of L(theta(alpha)) (see pipeline/experiments/interpolation_error.py). B_error<=0
    signals the interpolation path never strays, in L2 error, above the worse of its two
    endpoints' own errors.

    Args:
        l2_errors: e_{L^2}(theta(alpha)) at every swept alpha.
        l2_error_i, l2_error_j: e_{L^2}(theta_i), e_{L^2}(theta_j).

    Returns:
        The scalar B_error described above.
    """
    return loss_barrier_frankle(l2_errors, l2_error_i, l2_error_j)


def relative_loss_barrier(losses, loss_i, loss_j):
    """
    The interpolation path in units of the worse of its two endpoints:

        B_rel(alpha) = log_{10}( L(theta(alpha)) / max(L(theta_i),L(theta_j)) )

    Puts the path on a scale that's comparable across problems whose own
    losses differ by orders of magnitude, sharing the reference of
    `loss_barrier_frankle` so that zero is exactly the linear-mode-
    connectivity threshold: B_rel<=0 means theta(alpha) is no worse than the
    endpoint the pair already had, B_rel>0 means the path climbs above both.

    Feeding the whole L(theta(alpha)) curve returns the curve
    (pipeline/experiments/loss_barrier.py plots it); feeding only its peak
    sup_alpha L(theta(alpha)) returns the scalar
    log_{10}( sup_alpha L / max(L_i,L_j) ), which is that curve's maximum and
    is <=0 exactly when `loss_barrier_frankle` is (see
    pipeline/experiments/soup_vs_barrier.py). Taking the log of the additive
    barrier itself is not an option any more: under this reference it can be
    zero or negative, which is the whole point of it.

    Args:
        losses: L(theta(alpha)).
        loss_i, loss_j: L(theta_i), L(theta_j).

    Returns:
        The scalar or array B_rel described above.
    """
    reference = max(max(loss_i, loss_j), EPS)
    return np.log10(np.asarray(losses) / reference)


def sign_rebasin_margin(barrier_git, barrier_sign):
    """
    How many decades lower a barrier Sign Re-Basin leaves than Git Re-Basin does, on the same
    pair of ingredients aligned by the same matching criterion:

        delta = log_{10}( B_git / B_sign )

    Positive => quotienting the odd symmetry of tanh helped (Sign left the lower barrier);
    zero => the two families returned the same barrier, which is what happens once the
    ingredients share a trajectory and the signed search collapses onto the unsigned one.
    Delegates to `log10_score_ratio`; this wrapper exists only to name the paired
    Sign-against-Git use case.

    Both barriers must be > 0, so the caller drops the pairs that are already connected
    (B <= 0 under either method), where the ratio is undefined (see
    pipeline/experiments/alignment_identity.py).

    Args:
        barrier_git: B(theta_i,theta_j) after Git Re-Basin alignment (see
            `loss_barrier_frankle`).
        barrier_sign: The same pair after Sign Re-Basin alignment. Must be > 0.

    Returns:
        The scalar or array delta described above, in decades.
    """
    return log10_score_ratio(barrier_git, barrier_sign)


def acts_as_identity(barrier_aligned, barrier_naive, tolerance=IDENTITY_TOLERANCE):
    """
    Whether an alignment left the interpolation path where it already was:

        | B_aligned - B_naive | <= tolerance * max(1, |B_naive|)

    True means the transformation acted as the identity on the segment, which is evidence of
    the identity element but not proof of it: a permutation swapping two functionally
    indistinguishable units gives the same number. The direct measure that settles it is
    `identity_measures` (see pipeline/experiments/alignment_identity.py, which reports both).

    The tolerance is mixed rather than relative on purpose. The branching regimes reach
    barriers small enough that dividing by them turns rounding into signal (a purely relative
    test reports 97.2% where the mixed one reports 100%).

    Args:
        barrier_aligned: B(theta_i,theta_j) after alignment.
        barrier_naive: The same pair before alignment.
        tolerance: Scale of the mixed tolerance above.

    Returns:
        The bool or bool array described above.
    """
    aligned = np.asarray(barrier_aligned)
    naive = np.asarray(barrier_naive)
    return np.abs(aligned - naive) <= tolerance * np.maximum(1.0, np.abs(naive))


def identity_measures(units_fixed, signs_flipped, units_total):
    """
    How far a recovered re-basin element sits from the identity, as fractions of the network:

        frac_units_fixed   = units_fixed / units_total
        frac_signs_flipped = signs_flipped / units_total
        is_identity        = (units_fixed == units_total) and (signs_flipped == 0)

    `frac_units_fixed` counts the fixed points of the permutation (pi(i) = i) and ignores the
    signs on purpose, so it measures distance to the identity PERMUTATION; `is_identity` is
    the two conditions together, i.e. the identity ELEMENT of the group. The scale has two
    anchors: 1 is the identity permutation, and 1/width is what a uniform random permutation
    fixes (one expected fixed point per layer, over `units_total` = depth x width).

    Args:
        units_fixed: Units the permutation leaves in place, summed over the hidden layers.
        signs_flipped: Units whose sign was inverted, summed the same way.
        units_total: Permutable units of the network (see
            utilities/alignment_recovery.py::identity_stats, which counts all three).

    Returns:
        A dict with "frac_units_fixed", "frac_signs_flipped" and "is_identity".
    """
    return {
        "frac_units_fixed": units_fixed / units_total,
        "frac_signs_flipped": signs_flipped / units_total,
        "is_identity": units_fixed == units_total and signs_flipped == 0,
    }


def _term_or_zero(term):
    if term is None:
        return 0.0
    value = float(term)
    if np.isnan(value):
        return 0.0
    return value


def loss_term_shares(l_pde, l_bc, l_ic):
    """
    The fraction of the physics score carried by each of its three terms:

        s_mu = L_mu / (l_pde + l_bc + l_ic),  mu in {pde, bc, ic}

    with s_pde + s_bc + s_ic = 1 (matches utilities/evaluation.py's own
    physics_score = l_pde + l_bc + l_ic). Terms a hard-constrained problem
    does not have are passed as None (or NaN) and returned as 0.0, the same
    convention physics_score itself uses for a missing term.

    Args:
        l_pde: The PDE residual loss term. Always present.
        l_bc: The boundary condition loss term, or None/NaN if the problem
            is hard-constrained.
        l_ic: The initial condition loss term, or None/NaN if the problem
            is hard-constrained.

    Returns:
        (s_pde, s_bc, s_ic), the three shares described above; all 0.0 if
        every present term is exactly zero.
    """
    terms = [_term_or_zero(l_pde), _term_or_zero(l_bc), _term_or_zero(l_ic)]

    total = sum(terms)
    if total <= 0:
        return 0.0, 0.0, 0.0

    shares = []
    for term in terms:
        shares.append(term / total)
    return tuple(shares)


def ensemble_gain(y_ensemble):
    """
    The ensemble's benefit over the pool's best individual model, on the same log-ratio
    scale as y(u) but sign-flipped:

        gain(u_bar) = -y(u_bar) = -log_{10}( e_{L^2}(u_bar) / e_{L^2}(u_best) )

    y(u) (see log10_error_ratio) is positive when a model is worse than the oracle, so
    flipping its sign makes "positive" mean the ensemble helped: gain>0 => the ensemble beats
    the best individual model (the Krogh-Vedelsby ambiguity term paid off); gain<0 => the
    ensemble is worse; gain=0 => a tie.

    Args:
        y_ensemble: y(u) for the ensemble winner (see y_score in
            pipeline/experiments/best_average_vs_best_model.py).

    Returns:
        The scalar or array gain(u_bar) described above.
    """
    return -np.asarray(y_ensemble)


def soup_gain_over_oracle(y_soup_vs_oracle):
    """
    How much the best soup beat the pool's ORACLE-picked ingredient (the one ranked first by
    L2 error, not by the physics score), on the same log-ratio scale as y(u) but sign-flipped:

        gain = -y_soup_vs_oracle = -log_{10}( e_{L^2}(soup) / e_{L^2}(u_oracle) )

    where y_soup_vs_oracle is y(u) (see log10_error_ratio) computed with the ORACLE
    ingredient's L2 error as the reference, instead of the usual score-picked one. Positive
    => the soup beat the oracle (a genuine improvement, not attainable by simply keeping a
    different single ingredient); negative => it didn't; NaN => no soup exists for that
    configuration.

    Args:
        y_soup_vs_oracle: y(u) for the best soup, referenced against the oracle ingredient's
            L2 error (see pipeline/experiments/selection_noise.py).

    Returns:
        The scalar or array gain described above.
    """
    return -np.asarray(y_soup_vs_oracle)


def _rank(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    for position, index in enumerate(order):
        ranks[index] = position
    return ranks


def spearman_rho(x, y):
    """
    Spearman rank correlation between two equal-length vectors, computed without scipy:

        rho = corr( rank(x), rank(y) )

    the Pearson correlation of the two vectors' own ranks.

    Args:
        x, y: Equal-length sequences of paired values, already free of NaNs (the caller
            drops invalid pairs first; see pipeline/experiments/soup_ensemble_tradeoff.py).

    Returns:
        The scalar rho in [-1, 1] described above; NaN if fewer than two pairs are given.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return float("nan")
    return float(np.corrcoef(_rank(x), _rank(y))[0, 1])


def kendall_pair_counts(x, y):
    """
    The pair counts Kendall's tau is built from, over every unordered pair (i,j)
    of a single pool:

        concordant: x and y order the pair the same way
        discordant: they order it the opposite way
        tie_x, tie_y: x_i == x_j, y_i == y_j

    A pair tied in either coordinate orders neither way, so it counts towards
    tie_x/tie_y instead of towards C/D; a pair tied in both counts towards both
    tie counts. The four therefore do not partition n_pairs.

    Orders are compared by the sign of each difference, not by their product:
    the values here are physics scores and L2 errors down at 1e-5 and below, so
    a product of two differences can underflow to zero and turn a concordant
    pair into a discordant one.

    Args:
        x, y: Equal-length sequences of paired values, already free of NaNs.

    Returns:
        A dict with "n" (the pool size), "n_pairs" = n(n-1)/2, "concordant",
        "discordant", "tie_x" and "tie_y".
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)

    concordant, discordant, tie_x, tie_y = 0, 0, 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0:
                tie_x += 1
            if dy == 0:
                tie_y += 1
            if dx == 0 or dy == 0:
                continue
            if (dx > 0) == (dy > 0):
                concordant += 1
            else:
                discordant += 1

    return {
        "n": n,
        "n_pairs": n * (n - 1) // 2,
        "concordant": concordant,
        "discordant": discordant,
        "tie_x": tie_x,
        "tie_y": tie_y,
    }


def kendall_tau_b_denominator(counts):
    """
    The tie-corrected pair count tau-b normalises by, sqrt((n0-n1)(n0-n2)), for
    one pool's `kendall_pair_counts`. Public because the pooled estimator is a
    ratio of sums of exactly this quantity (see `stratified_kendall_tau`), so a
    caller resampling blocks can rebuild that same ratio instead of a different
    statistic (see pipeline/experiments/score_fidelity.py's bootstrap).
    """
    n_pairs = counts["n_pairs"]
    return math.sqrt((n_pairs - counts["tie_x"]) * (n_pairs - counts["tie_y"]))


def kendall_tau_b(counts):
    """
    Kendall's tau-b of one pool, from its `kendall_pair_counts`:

        tau_b = (C - D) / sqrt((n0 - n1)(n0 - n2))

    with n0 = n(n-1)/2 and n1, n2 the tie counts. +1 = the two criteria rank the
    pool identically, -1 = they invert it, 0 = no relationship.

    Args:
        counts: A `kendall_pair_counts` dict.

    Returns:
        The scalar tau_b described above; NaN if one criterion ties every pair
        (the denominator vanishes and no ranking exists to agree with).
    """
    denominator = kendall_tau_b_denominator(counts)
    if denominator <= 0:
        return float("nan")
    return (counts["concordant"] - counts["discordant"]) / denominator


def stratified_kendall_tau(counts_per_block):
    """
    Kendall's tau-b pooled over independent blocks, comparing pairs only WITHIN
    each block:

        tau = sum_b (C_b - D_b) / sum_b sqrt((n0 - n1)(n0 - n2))_b

    The blocks here are the configurations (training_regime, problem, arch), and
    the two criteria are the physics score and the L2 relative error.

    Args:
        counts_per_block: One `kendall_pair_counts` dict per block.

    Returns:
        A dict with "kendall_tau", "s_statistic" (S), "z_statistic", "p_value"
        (two-sided), "n_blocks", "n_items", and the summed "concordant",
        "discordant", "tie_x", "tie_y", "n_pairs". kendall_tau and p_value are
        NaN if no block contributes a usable pair.
    """
    s_statistic = 0.0
    denominator = 0.0
    null_variance = 0.0
    n_items = 0
    totals = {"concordant": 0, "discordant": 0, "tie_x": 0, "tie_y": 0, "n_pairs": 0}

    for counts in counts_per_block:
        s_statistic += counts["concordant"] - counts["discordant"]
        denominator += kendall_tau_b_denominator(counts)
        n = counts["n"]
        null_variance += n * (n - 1) * (2 * n + 5) / 18.0
        n_items += n
        for key in totals:
            totals[key] += counts[key]

    if denominator <= 0:
        tau = float("nan")
    else:
        tau = s_statistic / denominator

    if null_variance <= 0:
        z_statistic, p_value = float("nan"), float("nan")
    else:
        z_statistic = s_statistic / math.sqrt(null_variance)
        p_value = math.erfc(abs(z_statistic) / math.sqrt(2))

    result = {
        "kendall_tau": tau,
        "s_statistic": s_statistic,
        "z_statistic": z_statistic,
        "p_value": p_value,
        "n_blocks": len(counts_per_block),
        "n_items": n_items,
    }
    result.update(totals)
    return result


def nonlinear_distortion(u_ensemble, u_soup):
    """
    The pointwise gap between function-space and parameter-space averaging of
    the same ingredients:

        Delta_NL(x) = ubar(x) - u_soup(x)

    where ubar is the uniform output ensemble's prediction and u_soup is the
    uniform weight soup's prediction, both built from the same ingredient set
    (see pipeline/experiments/nonlinear_distortion.py).

    Args:
        u_ensemble: Ensemble prediction ubar(x), shape (N, n_outputs).
        u_soup: Soup prediction u_soup(x), same shape.

    Returns:
        The array Delta_NL described above, shape (N, n_outputs). Zero
        everywhere iff the parametrisation is affine along the segment the
        ingredients span.
    """
    return np.asarray(u_ensemble) - np.asarray(u_soup)


def relative_nonlinear_distortion(u_ensemble, u_soup, u_reference):
    """
    The nonlinear distortion (see `nonlinear_distortion`) in units of the
    reference solution's own size:

        ||Delta_NL||_L2 / ||u*||_L2

    one scalar, with the norm taken over every grid point AND every output
    component together.

    Args:
        u_ensemble: Ensemble prediction ubar(x), shape (N, n_outputs).
        u_soup: Soup prediction u_soup(x), same shape.
        u_reference: Reference solution u*(x), same shape.

    Returns:
        The scalar ratio described above.
    """
    delta = nonlinear_distortion(u_ensemble, u_soup)
    return float(np.linalg.norm(delta) / np.linalg.norm(u_reference))


def loss_term_blowup(term_soup, term_reference):
    """
    How many orders of magnitude one loss term mu inflates in the soup,
    relative to the best ingredient of the same pool:

        log_{10}( L_mu(soup) / L_mu(best ingredient) )

    Positive => the soup's term mu is worse (larger) than the best
    ingredient's; negative => it improved.

    Args:
        term_soup: The soup's value of loss term mu (l_pde, l_bc, or l_ic).
        term_reference: The best ingredient's value of the same term. Must
            be > 0.

    Returns:
        The scalar or array log_{10}(term_soup / term_reference) described
        above.
    """
    return log10_score_ratio(term_soup, term_reference)
