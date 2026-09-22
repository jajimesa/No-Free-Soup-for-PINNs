from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment

try:                                        # as a package
    from .symmetry import (
        Params, SignedPerm, act, distance, hidden_activations,
        identity_element, inner, q_matrices, sigma_tanh,
    )
except ImportError:                         # run from this directory
    from symmetry import (
        Params, SignedPerm, act, distance, hidden_activations,
        identity_element, inner, q_matrices, sigma_tanh,
    )


# =====================================================================
# 1. The two assignment subproblems
# =====================================================================

def solve_lap(A: np.ndarray) -> np.ndarray:
    """
    LAP(A) = argmax_{pi in P_d}  sum_{j=1}^d A_{pi(j), j}.

    scipy returns (rows, cols) with rows = 0,1,...,d-1 and cols[i] the column
    matched to row i. In our convention the row is pi(j) and the column is j,
    so cols = pi^{-1} and has to be inverted:

        cols[i] = j  with  pi(j) = i   =>   pi[j] = i

    Args:
        A: Square score matrix.

    Returns:
        The maximising permutation, 0-indexed with `pi[j] = pi(j)`.
    """
    d = A.shape[0]
    assert A.shape == (d, d)
    rows, cols = linear_sum_assignment(A, maximize=True)
    assert np.array_equal(rows, np.arange(d))

    pi = np.empty(d, dtype=int)
    for i in range(d):
        j = cols[i]
        pi[j] = i
    return pi


def solve_signed_lap(A: np.ndarray) -> SignedPerm:
    """
    Solves EXACTLY the single-layer subproblem over the signed group:

        max_{Q in G_d} <Q, A>_F   =   max_{P in P_d} <P, |A|>_F

    Two-line proof (and that is why the code is two lines): writing Q = S P
    with Q_{ij} = eps_i delta_{i,pi(j)},

        <Q, A>_F = sum_j eps_{pi(j)} A_{pi(j), j},

    which for fixed P is separable in the signs (pi is a bijection, so each
    eps appears in exactly one summand); the maximum of each summand is
    |A_{pi(j),j}| at eps_{pi(j)} = sign(A_{pi(j),j}).

    Args:
        A: Square score matrix, A[i, j] = affinity of reference unit i with
            candidate unit j. Must be linear in the candidate features.

    Returns:
        The element (xi*, pi*) of G_d with pi* = LAP(|A|) and eps* the sign of
        the matched entry (+1 when it vanishes).
    """
    d = A.shape[0]
    pi = solve_lap(np.abs(A))

    eps = np.ones(d)
    for j in range(d):
        a = A[pi[j], j]
        if a > 0:
            eps[pi[j]] = +1.0
        elif a < 0:
            eps[pi[j]] = -1.0
        else:
            eps[pi[j]] = +1.0          # vanishing matched entry: any sign will do
    return SignedPerm(pi, eps)


def lap_value(A: np.ndarray, g: SignedPerm) -> float:
    """
    <Q, A>_F = sum_j eps_{pi(j)} A_{pi(j), j}, computed with the loop.

    Args:
        A: Square score matrix.
        g: Element of G_d.

    Returns:
        The value of the subproblem at `g`.
    """
    total = 0.0
    for j in range(g.d):
        total += g.eps[g.pi[j]] * A[g.pi[j], j]
    return float(total)


# =====================================================================
# 2. Alignment objective
# =====================================================================

def alignment_objective(theta: Params, theta_p: Params, g: list) -> float:
    """
    <theta, g(theta')>. Since the action is an isometry,

        argmin_g ||g(theta') - theta||^2  =  argmax_g <theta, g(theta')>

    because ||g(theta') - theta||^2 = ||theta||^2 + ||theta'||^2 - 2<theta, g(theta')>.

    Args:
        theta: Reference parameters.
        theta_p: Candidate parameters.
        g: List of `L` `SignedPerm`.

    Returns:
        The inner product <theta, g(theta')>.
    """
    return inner(theta, act(theta_p, g))


def alignment_distance(theta: Params, theta_p: Params, g: list) -> float:
    """
    ||g(theta') - theta||.

    Args:
        theta: Reference parameters.
        theta_p: Candidate parameters.
        g: List of `L` `SignedPerm`.

    Returns:
        The residual after applying `g` to the candidate.
    """
    return distance(act(theta_p, g), theta)


def identity_action(theta: Params) -> list:
    """
    g = (I, ..., I), L elements.

    Args:
        theta: Parameters, used for the widths only.

    Returns:
        The identity of Gamma = prod_l G_{d_l}.
    """
    d = theta.widths
    return [identity_element(d[l]) for l in range(1, theta.L + 1)]


# =====================================================================
# 3. Activation matching
# =====================================================================

def cross_correlation(H: np.ndarray, H_p: np.ndarray) -> np.ndarray:
    """
    C = H H'^T, with H, H' of shape (d, N).

        C_{ij} = < row i of H , row j of H' >
               = < activations of neuron i of theta ,
                   activations of neuron j of theta' >

    Row = neuron of the REFERENCE, column = neuron of the CANDIDATE.

    Args:
        H: Reference activations, shape (d, N).
        H_p: Candidate activations, shape (d, N).

    Returns:
        The (d, d) cross-correlation matrix.
    """
    assert H.shape[0] == H_p.shape[0] and H.shape[1] == H_p.shape[1]
    return H @ H_p.T


def activation_matching(
    theta: Params,
    theta_p: Params,
    X: np.ndarray,
    signed: bool = True,
    sigma=sigma_tanh,
    return_costs: bool = False,
):
    """
    Activation matching, signed (Signed-AM) or unsigned (Git Re-Basin AM).

    For every layer l = 1, ..., L it builds C_l = H_l H'_l^T and solves

        Q_l* = argmin_Q ||H_l - Q H'_l||_F^2  =  argmax_Q <Q, C_l>_F

    (the equivalence uses the orthogonality of Q:
     ||H - Q H'||_F^2 = ||H||_F^2 + ||H'||_F^2 - 2 <Q, C>_F).

    The L layers DECOUPLE: H'_l is computed from the UNtransformed theta', so
    there is no coordinate descent and every subproblem is solved globally.

    Args:
        theta: Reference parameters.
        theta_p: Candidate parameters, matched onto the reference.
        X: Matching points, shape (N, d_0).
        signed: Whether to search over G_d rather than P_d.
        sigma: Activation, applied elementwise.
        return_costs: Whether to also return the cost matrices.

    Returns:
        The list of `L` `SignedPerm`; or `(g, costs)` if `return_costs`, with
        `costs = [None, C_1, ..., C_L]`.
    """
    L = theta.L
    H = hidden_activations(theta, X, sigma)
    H_p = hidden_activations(theta_p, X, sigma)

    g = []
    costs = [None]
    for l in range(1, L + 1):
        C = cross_correlation(H[l], H_p[l])

        if signed:
            g.append(solve_signed_lap(C))
        else:
            g.append(SignedPerm(solve_lap(C), np.ones(C.shape[0])))
        costs.append(C)

    if return_costs:
        return g, costs
    return g


# =====================================================================
# 4. Weight matching
# =====================================================================

def matching_matrix(theta: Params, theta_p: Params, g: list, l: int) -> np.ndarray:
    """
    The score matrix of the layer-l subproblem, AS WRITTEN:

        M_l = W_l Q_{l-1} W'_l^T  +  b_l b'_l^T  +  W_{l+1}^T Q_{l+1} W'_{l+1}

    with Q_0 = I_{d_0} and Q_{L+1} = I_{d_{L+1}}.

    It comes from collecting the terms of the objective <theta, g(theta')>
    that involve Q_l, using the three Frobenius-product identities:

        <W_l,     Q_l W'_l Q_{l-1}^T>  = <Q_l, W_l Q_{l-1} W'_l^T>
        <b_l,     Q_l b'_l>            = <Q_l, b_l b'_l^T>
        <W_{l+1}, Q_{l+1} W'_{l+1} Q_l^T> = <Q_l, W_{l+1}^T Q_{l+1} W'_{l+1}>

    Note: here theta_p is ALWAYS the ORIGINAL, untransformed candidate; the
    neighbouring Q enter explicitly. This is the paper's absolute
    parametrisation.

    Args:
        theta: Reference parameters.
        theta_p: Candidate parameters, untransformed.
        g: Current list of `L` `SignedPerm`.
        l: Hidden layer index, 1 <= l <= L.

    Returns:
        The (d_l, d_l) score matrix M_l.
    """
    L = theta.L
    assert 1 <= l <= L
    Q = q_matrices(theta, g)

    term_W = theta.W[l] @ Q[l - 1] @ theta_p.W[l].T
    term_b = np.outer(theta.b[l], theta_p.b[l])
    term_next = theta.W[l + 1].T @ Q[l + 1] @ theta_p.W[l + 1]

    return term_W + term_b + term_next


def weight_matching(
    theta: Params,
    theta_p: Params,
    g_init: list = None,
    signed: bool = True,
    max_iter: int = 100,
    seed: int = 0,
    verbose: bool = False,
) -> list:
    """
    Coordinate descent over Gamma = prod_l Gamma_{d_l}, with
    Gamma_{d_l} = G_{d_l} (`signed=True`) or P_{d_l} (`signed=False`).

    At every update:
        1. builds M_l with the current neighbouring Q
        2. replaces Q_l by an EXACT maximiser of <Q, M_l> over the group
        3. the objective <theta, g(theta')> cannot decrease, because the
           current Q_l is feasible in its own subproblem

    It stops when a full sweep produces no strict increase: a PARTIAL optimum
    (optimal with respect to every single-layer update).

    CAREFUL: layerwise-uniform sign flips are invisible to these single-layer
    updates. Use `multistart_weight_matching`.

    Args:
        theta: Reference parameters.
        theta_p: Candidate parameters, matched onto the reference.
        g_init: Initial iterate; the identity if omitted.
        signed: Whether each subproblem is solved over G_d rather than P_d.
        max_iter: Maximum number of sweeps.
        seed: RNG seed for the layer visiting order.
        verbose: Whether to print the per-update gains.

    Returns:
        The terminal iterate, a list of `L` `SignedPerm`.
    """
    L = theta.L
    g = identity_action(theta) if g_init is None else [
        SignedPerm(e.pi.copy(), e.eps.copy()) for e in g_init
    ]
    rng = np.random.default_rng(seed)

    for iteration in range(max_iter):
        progress = False
        for l in rng.permutation(np.arange(1, L + 1)):
            l = int(l)
            M = matching_matrix(theta, theta_p, g, l)

            old_value = lap_value(M, g[l - 1])                    # <current Q_l, M_l>
            g_new = solve_signed_lap(M) if signed else \
                SignedPerm(solve_lap(M), np.ones(M.shape[0]))
            new_value = lap_value(M, g_new)                       # = max over the group

            assert new_value >= old_value - 1e-9, "the objective decreased"
            if new_value > old_value + 1e-12:
                progress = True
            if verbose:
                print(f"  sweep {iteration} layer {l}: gain = {new_value - old_value:+.6e}")

            g[l - 1] = g_new

        if not progress:
            break

    return g


def multistart_weight_matching(
    theta: Params,
    theta_p: Params,
    pattern_budget: int = 256,
    max_iter: int = 100,
    seed: int = 0,
    verbose: bool = False,
    return_objective: bool = False,
):
    """
    Multistart Signed-WM.

    Battery of initialisations:
        {identity, pi* = terminal iterate of the UNSIGNED descent}   x   H

    where H = {-1,+1}^L if 2^L <= `pattern_budget`, and otherwise
    {(+1,...,+1), (-1,...,-1)} plus random patterns until the budget is spent.
    Each initialisation is Q_l^{(0)} = eta_l P_l^{(0)}.

    It returns the terminal iterate with the largest <theta, g(theta')>. Hence:
      - it is never worse than unsigned weight matching (domination), and
      - it repairs EXACTLY any uniform flip present in the battery.

    Args:
        theta: Reference parameters.
        theta_p: Candidate parameters, matched onto the reference.
        pattern_budget: Maximum number of sign patterns tried (256 covers all
            patterns for L <= 8).
        max_iter: Maximum number of sweeps per descent.
        seed: RNG seed (layer visiting order, random patterns).
        verbose: Whether to print each restart's objective.
        return_objective: Whether to also return the best objective value.

    Returns:
        The best terminal iterate; or `(g, objective)` if `return_objective`.
    """
    L = theta.L
    d = theta.widths
    rng = np.random.default_rng(seed)

    # pi*: terminal iterate of the unsigned descent, to inherit its progress
    pi_star = weight_matching(theta, theta_p, signed=False, max_iter=max_iter, seed=seed)

    # battery of layerwise sign patterns
    if 2 ** L <= pattern_budget:
        patterns = [np.array(eta, dtype=float) for eta in itertools.product((1.0, -1.0), repeat=L)]
    else:
        patterns = [np.ones(L), -np.ones(L)]
        seen = {tuple(p) for p in patterns}
        while len(patterns) < pattern_budget:
            eta = rng.choice([-1.0, 1.0], size=L)
            if tuple(eta) not in seen:
                seen.add(tuple(eta))
                patterns.append(eta)

    identity = [identity_element(d[l]) for l in range(1, L + 1)]

    best_obj, best_g = -np.inf, None
    for name, base in (("id", identity), ("pi*", pi_star)):
        for eta in patterns:
            g_init = [
                SignedPerm(base[l - 1].pi.copy(), float(eta[l - 1]) * np.ones(d[l]))
                for l in range(1, L + 1)
            ]
            g = weight_matching(theta, theta_p, g_init=g_init, signed=True,
                                max_iter=max_iter, seed=seed)
            obj = alignment_objective(theta, theta_p, g)
            if verbose:
                print(f"  init={name:3s} eta={tuple(int(e) for e in eta)}: obj = {obj:+.6f}")
            if obj > best_obj:
                best_obj, best_g = obj, g

    if return_objective:
        return best_g, best_obj
    return best_g


# =====================================================================
# 5. High-level interface: the four aligners
# =====================================================================

def git_rebasin_am(theta, theta_p, X, **kw):
    """Git Re-Basin, activation matching (permutations only)."""
    return activation_matching(theta, theta_p, X, signed=False, **kw)


def git_rebasin_wm(theta, theta_p, **kw):
    """Git Re-Basin, weight matching (permutations only)."""
    return weight_matching(theta, theta_p, signed=False, **kw)


def sign_rebasin_am(theta, theta_p, X, **kw):
    """Sign Re-Basin, activation matching (hyperoctahedral group, exact per layer)."""
    return activation_matching(theta, theta_p, X, signed=True, **kw)


def sign_rebasin_wm(theta, theta_p, **kw):
    """Sign Re-Basin, weight matching with multistart."""
    return multistart_weight_matching(theta, theta_p, **kw)
