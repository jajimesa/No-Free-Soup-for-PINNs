from __future__ import annotations

import itertools

import numpy as np

from symmetry import (
    Params, SignedPerm, act, distance, forward, frobenius, hidden_activations,
    invert_permutation, norm, permutation_matrix, permute_signs, q_matrices,
    sign_matrix, uniform_flip,
)
from matching import (
    activation_matching, alignment_distance, alignment_objective,
    identity_action, lap_value, matching_matrix, multistart_weight_matching,
    solve_lap, solve_signed_lap, weight_matching,
)


PASS, FAIL = "  OK  ", " FAIL "
_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"[{PASS if ok else FAIL}] {name}" + (f"   {detail}" if detail else ""))


# ===========================================================================
# Fixtures: random networks, random group elements and the brute-force
# maximum over G_d. Test scaffolding, deliberately kept out of the library.
# ===========================================================================

def random_params(widths: list, rng: np.random.Generator, bias_scale: float = 0.3) -> Params:
    """Random network with widths [d_0, ..., d_{L+1}]."""
    W = [None]
    b = [None]
    for l in range(1, len(widths)):
        W.append(rng.normal(size=(widths[l], widths[l - 1])) / np.sqrt(widths[l - 1]))
        b.append(bias_scale * rng.normal(size=widths[l]))
    return Params(W, b)


def random_element(d: int, rng: np.random.Generator, signed: bool = True) -> SignedPerm:
    """Uniformly random element of G_d (or of P_d if `signed` is False)."""
    eps = rng.choice([-1.0, 1.0], size=d) if signed else np.ones(d)
    return SignedPerm(rng.permutation(d), eps)


def brute_force_max(A: np.ndarray, signed: bool) -> tuple:
    """
    Maximum over P_d (`signed=False`) or over the 2^d d! elements of G_d
    (`signed=True`), by enumeration. Only tractable for d <= 7.
    """
    d = A.shape[0]
    sign_patterns = (
        [np.asarray(e, dtype=float) for e in itertools.product((1.0, -1.0), repeat=d)]
        if signed else [np.ones(d)]
    )
    best_val, best_g = -np.inf, None
    for perm in itertools.permutations(range(d)):
        pi = np.array(perm, dtype=int)
        for eps in sign_patterns:
            g = SignedPerm(pi, eps)
            v = lap_value(A, g)
            if v > best_val:
                best_val, best_g = v, g
    return best_val, best_g


# =====================================================================
# Basic definitions of the group
# =====================================================================

def test_conventions():
    print("\n--- Matrix conventions (Definitions) ---")
    pi = np.array([1, 2, 0])                      # pi(0)=1, pi(1)=2, pi(2)=0
    eps = np.array([-1.0, -1.0, 1.0])
    P, S = permutation_matrix(pi), sign_matrix(eps)
    Q = S @ P

    check("P_{ij} = delta_{i,pi(j)}",
          np.array_equal(P, np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)))
    check("P e_j = e_{pi(j)}",
          all(np.array_equal(P @ np.eye(3)[:, j], np.eye(3)[:, pi[j]]) for j in range(3)))
    check("Q_{ij} = eps_i delta_{i,pi(j)}",
          all(abs(Q[i, j] - eps[i] * (1.0 if i == pi[j] else 0.0)) < 1e-15
              for i in range(3) for j in range(3)))
    check("Q^T Q = I  (Q orthogonal)", np.allclose(Q.T @ Q, np.eye(3)))
    check("S P != P S  (semidirect, not direct)", not np.allclose(S @ P, P @ S))
    check("P S(xi) = S(pi . xi) P",
          np.allclose(P @ S, sign_matrix(permute_signs(pi, eps)) @ P))
    check("(P X)_{i,:} = X_{pi^{-1}(i),:}",
          np.allclose(P @ np.arange(9.0).reshape(3, 3),
                      np.arange(9.0).reshape(3, 3)[invert_permutation(pi), :]))


def test_group_law():
    print("\n--- Group law of G_d (Definition: set, composition, action) ---")
    rng = np.random.default_rng(0)
    d = 6
    ok_comp = ok_inv = ok_id = True
    for _ in range(200):
        g1, g2 = random_element(d, rng), random_element(d, rng)
        ok_comp &= np.allclose(g1.compose(g2).matrix(), g1.matrix() @ g2.matrix())
        ok_inv &= np.allclose(g1.inverse().matrix(), g1.matrix().T)
        ok_id &= np.allclose(g1.compose(g1.inverse()).matrix(), np.eye(d))
    check("(xi,pi).(zeta,rho) = (xi (*) (pi.zeta), pi o rho)  ==  Q_1 Q_2", ok_comp)
    check("(xi,pi)^{-1} = (pi^{-1}.xi, pi^{-1})  ==  Q^T", ok_inv)
    check("g g^{-1} = e", ok_id)
    check("|G_d| = 2^d d!  (enumeration for d=4)",
          len({(tuple(p), tuple(s))
               for p in itertools.permutations(range(4))
               for s in itertools.product((1.0, -1.0), repeat=4)}) == 2 ** 4 * 24)


# =====================================================================
# Invariance, equivariance, isometry
# =====================================================================

def test_invariance():
    print("\n--- Functional invariance and isometry (Propositions) ---")
    rng = np.random.default_rng(1)
    widths = [2, 7, 5, 6, 1]
    theta = random_params(widths, rng)
    X = rng.normal(size=(50, 2))
    u = forward(theta, X)

    # pure permutations: valid for any sigma
    g_perm = [random_element(widths[l], rng, signed=False) for l in range(1, 4)]
    err_perm = np.abs(forward(act(theta, g_perm), X) - u).max()
    check("u_{pi(theta)} = u_theta  (permutations)", err_perm < 1e-12, f"err={err_perm:.2e}")

    # signed permutations: require sigma odd
    g_sign = [random_element(widths[l], rng, signed=True) for l in range(1, 4)]
    err_sign = np.abs(forward(act(theta, g_sign), X) - u).max()
    check("u_{g(theta)} = u_theta  (G_d, tanh odd)", err_sign < 1e-12, f"err={err_sign:.2e}")

    # equivariance of the activations: h~_l = Q_l h_l
    H = hidden_activations(theta, X)
    Ht = hidden_activations(act(theta, g_sign), X)
    Q = q_matrices(theta, g_sign)
    ok = all(np.allclose(Ht[l], Q[l] @ H[l]) for l in range(1, 4))
    check("h~_l(x) = Q_l h_l(x)  (equivariance)", ok)

    # isometry
    check("||g(theta')|| = ||theta'||  (isometry)",
          abs(norm(act(theta, g_sign)) - norm(theta)) < 1e-10)

    # equivalence min-distance <-> max-inner-product
    theta_p = random_params(widths, rng)
    consts = norm(theta) ** 2 + norm(theta_p) ** 2
    rng2 = np.random.default_rng(7)
    ok_eq = True
    for _ in range(30):
        g = [random_element(widths[l], rng2) for l in range(1, 4)]
        ok_eq &= abs(alignment_distance(theta, theta_p, g) ** 2
                     - (consts - 2 * alignment_objective(theta, theta_p, g))) < 1e-8
    check("||g(theta')-theta||^2 = ||theta||^2+||theta'||^2-2<theta,g(theta')>", ok_eq)

    # oddness of sigma is NECESSARY: with ReLU the signs break the function
    relu = lambda Z: np.maximum(Z, 0.0)
    err_relu = np.abs(forward(act(theta, g_sign), X, sigma=relu)
                      - forward(theta, X, sigma=relu)).max()
    check("with ReLU sign flips are NOT symmetries", err_relu > 1e-3,
          f"deviation={err_relu:.3e}")


# =====================================================================
# Proposition: exact sign elimination
# =====================================================================

def test_sign_elimination():
    print("\n--- Proposition: exact sign elimination in the layerwise subproblem ---")
    A = np.array([[0.1, -0.9, 0.2],
                  [0.3, 0.2, -0.8],
                  [0.7, 0.4, 0.1]])
    g = solve_signed_lap(A)
    bf_signed, _ = brute_force_max(A, signed=True)
    bf_perm, _ = brute_force_max(np.abs(A), signed=False)

    check("max_{G_d} <Q,A> = max_{P_d} <P,|A|>  (3x3 example)",
          abs(bf_signed - bf_perm) < 1e-12, f"{bf_signed:.6f} = {bf_perm:.6f}")
    check("solve_signed_lap attains the maximum over the group",
          abs(lap_value(A, g) - bf_signed) < 1e-12, f"{lap_value(A, g):.6f}")
    check("pi* = (3,1,2) and xi* = (-1,-1,+1)  [1-indexed]",
          [int(p) + 1 for p in g.pi] == [3, 1, 2] and list(g.eps) == [-1.0, -1.0, 1.0],
          f"pi*={[int(p) + 1 for p in g.pi]}, xi*={[int(e) for e in g.eps]}")

    rng = np.random.default_rng(3)
    ok_all = True
    for d in (2, 3, 4, 5):
        for _ in range(40):
            M = rng.normal(size=(d, d))
            g = solve_signed_lap(M)
            bf, _ = brute_force_max(M, signed=True)
            ok_all &= abs(lap_value(M, g) - bf) < 1e-10
    check("exactness vs brute force over the 2^d d! elements (d=2..5, 160 cases)", ok_all)

    ok_dom = True
    for _ in range(200):
        M = rng.normal(size=(6, 6))
        v_signed = lap_value(M, solve_signed_lap(M))
        v_perm = lap_value(M, SignedPerm(solve_lap(M), np.ones(6)))
        ok_dom &= v_signed >= v_perm - 1e-12
    check("max_{G_d} >= max_{P_d}  (domination, P_d subset G_d)", ok_dom)

    ok_zero = True
    for _ in range(50):
        M = rng.normal(size=(4, 4))
        M[rng.integers(4), rng.integers(4)] = 0.0
        g = solve_signed_lap(M)
        ok_zero &= np.all(np.abs(g.eps) == 1.0)
    check("vanishing matched entries -> eps = +1 (well defined)", ok_zero)


# =====================================================================
# Equation M_l and monotonicity of the descent
# =====================================================================

def test_matching_matrix():
    print("\n--- Equation M_l and monotonicity of the descent ---")
    rng = np.random.default_rng(5)
    widths = [2, 6, 5, 7, 1]
    L = 3
    theta, theta_p = random_params(widths, rng), random_params(widths, rng)
    g = [random_element(widths[l], rng) for l in range(1, L + 1)]

    # (a) <Q_l, M_l> collects exactly the terms of the objective carrying Q_l:
    #     varying Q_l alone changes the global objective by <Q_new - Q_old, M_l>
    ok_iso = True
    for l in range(1, L + 1):
        M = matching_matrix(theta, theta_p, g, l)
        base = alignment_objective(theta, theta_p, g)
        for _ in range(10):
            g2 = [SignedPerm(e.pi.copy(), e.eps.copy()) for e in g]
            g2[l - 1] = random_element(widths[l], rng)
            delta_obj = alignment_objective(theta, theta_p, g2) - base
            delta_M = lap_value(M, g2[l - 1]) - lap_value(M, g[l - 1])
            ok_iso &= abs(delta_obj - delta_M) < 1e-9
    check("<Q_l, M_l> isolates the objective terms containing Q_l", ok_iso)

    # (b) the three Frobenius-product identities, one by one
    Q = q_matrices(theta, g)
    l = 2
    ok3 = (
        abs(frobenius(theta.W[l], Q[l] @ theta_p.W[l] @ Q[l - 1].T)
            - frobenius(Q[l], theta.W[l] @ Q[l - 1] @ theta_p.W[l].T)) < 1e-10
        and abs(frobenius(theta.b[l], Q[l] @ theta_p.b[l])
                - frobenius(Q[l], np.outer(theta.b[l], theta_p.b[l]))) < 1e-10
        and abs(frobenius(theta.W[l + 1], Q[l + 1] @ theta_p.W[l + 1] @ Q[l].T)
                - frobenius(Q[l], theta.W[l + 1].T @ Q[l + 1] @ theta_p.W[l + 1])) < 1e-10
    )
    check("the 3 identities <W,QW'Q^T> = <Q, ...> hold", ok3)

    # (c) monotonicity of the objective along the descent
    objs = []
    g_run = identity_action(theta)
    rng_l = np.random.default_rng(0)
    for sweep in range(8):
        for l in rng_l.permutation(np.arange(1, L + 1)):
            l = int(l)
            M = matching_matrix(theta, theta_p, g_run, l)
            g_run[l - 1] = solve_signed_lap(M)
            objs.append(alignment_objective(theta, theta_p, g_run))
    check("objective non-decreasing at every update",
          all(objs[i + 1] >= objs[i] - 1e-9 for i in range(len(objs) - 1)),
          f"{objs[0]:.4f} -> {objs[-1]:.4f}")


# =====================================================================
# Lemma: layerwise-uniform sign flips
# =====================================================================

def test_uniform_flips():
    print("\n--- Lemma: layerwise-uniform sign flips, and the blind spot ---")
    rng = np.random.default_rng(11)
    widths = [2, 8, 8, 8, 1]
    L = 3
    theta = random_params(widths, rng)

    # (i)-(iv) of the lemma
    eta = np.array([-1.0, -1.0, -1.0])
    g_eta = uniform_flip(theta, eta)
    tf = act(theta, g_eta)
    eta_full = [1.0] + list(eta)                                   # eta_0 = 1
    ok_action = all(
        np.allclose(tf.W[l], eta_full[l] * eta_full[l - 1] * theta.W[l])
        and np.allclose(tf.b[l], eta_full[l] * theta.b[l])
        for l in range(1, L + 1)
    ) and np.allclose(tf.W[L + 1], eta_full[L] * theta.W[L + 1])
    check("W~_l = eta_l eta_{l-1} W_l,  b~_l = eta_l b_l,  W~_{L+1} = eta_L W_{L+1}", ok_action)

    unchanged = [l for l in range(2, L + 1) if np.allclose(tf.W[l], theta.W[l])]
    check("global flip: W_2,...,W_L UNCHANGED", unchanged == list(range(2, L + 1)),
          f"untouched interior layers: {unchanged}")

    check("g_eta is an involution",
          distance(act(tf, g_eta), theta) < 1e-12)

    signatures = set()
    for e in itertools.product((1.0, -1.0), repeat=L):
        flipped = act(theta, uniform_flip(theta, np.array(e)))
        signatures.add(tuple(np.round(np.concatenate([flipped.b[l] for l in range(1, L + 1)]), 12)))
    check("the 2^L elements are distinct as parameter maps",
          len(signatures) == 2 ** L, f"{len(signatures)} of {2 ** L}")

    # the blind spot
    d_cold = alignment_distance(theta, tf, weight_matching(theta, tf, seed=1))
    g_ms = multistart_weight_matching(theta, tf, seed=1)
    d_ms = alignment_distance(theta, tf, g_ms)
    check("cold-started Signed-WM GETS STUCK on the uniform flip",
          d_cold > 0.5 * norm(theta), f"residual={d_cold:.4f}  ||theta||={norm(theta):.4f}")
    check("multistart repairs it EXACTLY", d_ms < 1e-10, f"residual={d_ms:.2e}")
    check("aligned soup = theta  (zero interference)",
          distance(Params([None] + [0.5 * (theta.W[l] + act(tf, g_ms).W[l])
                                    for l in range(1, L + 2)],
                          [None] + [0.5 * (theta.b[l] + act(tf, g_ms).b[l])
                                    for l in range(1, L + 2)]), theta) < 1e-10)


# =====================================================================
# Proposition: exact recovery / unsigned failure
# =====================================================================

def test_recovery():
    print("\n--- Propositions: exact recovery and failure of unsigned matching ---")
    rng = np.random.default_rng(13)
    widths = [2, 32, 32, 32, 1]
    L = 3
    theta = random_params(widths, rng)
    X = rng.normal(size=(200, 2))

    g0 = [random_element(widths[l], rng, signed=True) for l in range(1, L + 1)]
    theta_p = act(theta, g0)

    # Signed-AM recovers Q_{0,l}^T
    g_am = activation_matching(theta, theta_p, X, signed=True)
    ok_inv = all(np.allclose(g_am[l - 1].matrix(), g0[l - 1].matrix().T) for l in range(1, L + 1))
    check("Signed-AM returns Q_l* = Q_{0,l}^T", ok_inv)
    check("g*(theta') = theta  (Signed-AM)",
          alignment_distance(theta, theta_p, g_am) < 1e-9,
          f"residual={alignment_distance(theta, theta_p, g_am):.2e}")

    # unsigned AM fails on the flips
    d_git_am = alignment_distance(theta, theta_p, activation_matching(theta, theta_p, X, signed=False))
    check("Git Re-Basin AM (unsigned) does NOT recover", d_git_am > 1e-3, f"residual={d_git_am:.4f}")

    # multistart WM recovers; unsigned WM does not
    g_wm = multistart_weight_matching(theta, theta_p, seed=2)
    d_wm = alignment_distance(theta, theta_p, g_wm)
    d_git_wm = alignment_distance(theta, theta_p, weight_matching(theta, theta_p, signed=False, seed=2))
    check("Multistart Signed-WM recovers", d_wm < 1e-9, f"residual={d_wm:.2e}")
    check("domination: signed <= unsigned", d_wm <= d_git_wm + 1e-12,
          f"{d_wm:.2e} <= {d_git_wm:.4f}")

    # Proposition (permutation-only matching cannot repair a sign flip):
    # one hidden layer, no output bias (the statement's convention), and
    # theta' = -theta the exact global flip.
    widths1 = [2, 10, 1]
    th1 = random_params(widths1, rng)
    th1.b[2][:] = 0.0                                  # the statement has no output bias
    minus = Params([None] + [-th1.W[l] for l in (1, 2)], [None] + [-th1.b[l] for l in (1, 2)])
    d = widths1[1]

    # neuron blocks n_j = (w_j, b_j, v_j) in R^{d_0+2}
    n = np.stack([np.concatenate([th1.W[1][j], [th1.b[1][j]], [th1.W[2][0, j]]])
                  for j in range(d)])
    rho = min(np.linalg.norm(n[i] + n[j]) for i in range(d) for j in range(i, d))

    # min_pi sum_j ||n_j + n_{pi(j)}||^2 is an assignment problem: solved with
    # the same LAP (minimising), without enumerating the d! permutations
    from scipy.optimize import linear_sum_assignment
    cost = np.zeros((d, d))
    for j in range(d):
        for k in range(d):
            cost[j, k] = float(np.sum((n[j] + n[k]) ** 2))
    rows, cols = linear_sum_assignment(cost, maximize=False)
    best_perm = float(cost[rows, cols].sum())

    check("min_pi ||pi(-theta)-theta||^2 = min_pi sum_j ||n_j+n_{pi(j)}||^2 >= d rho^2 > 0",
          best_perm >= d * rho ** 2 - 1e-9 and rho > 0,
          f"{best_perm:.4f} >= {d * rho ** 2:.4f} > 0")
    check("the min over G_d is 0, attained at ((-1,...,-1), id)",
          alignment_distance(th1, minus, [SignedPerm(np.arange(d), -np.ones(d))]) < 1e-12)


# =====================================================================
# Pipeline compatibility (deepxde state dicts)
# =====================================================================

def test_state_dict_roundtrip():
    print("\n--- Adapter state dict <-> Params ---")
    from symmetry import from_state_dict, to_state_dict
    rng = np.random.default_rng(19)
    theta = random_params([2, 64, 64, 1], rng)
    sd = to_state_dict(theta)
    check("keys in the dde.nn.FNN format",
          set(sd) == {f"linears.{i}.{p}" for i in range(3) for p in ("weight", "bias")})
    check("lossless round trip", distance(from_state_dict(sd), theta) < 1e-15)


# =====================================================================
# Back-end equivalence
# =====================================================================

def _q_from_pair(P, s):
    """PLeaS stores Q as a pair (P, s) with (Q x)_i = s[i] x[P[i]]."""
    d = len(P)
    Q = np.zeros((d, d))
    for i in range(d):
        Q[i, int(P[i])] = float(s[i])
    return Q


def test_backend_equivalence():
    print("\n--- Back-end equivalence with the PLeaS implementation ---")
    rng = np.random.default_rng(23)

    # --- NOT a divergence: incremental vs absolute weight matching -----
    # PLeaS lets the candidate accumulate the transform, so the matrix it
    # builds is A = M_l Q_l^T and it maximises over an increment R, then
    # composes R Q_l. Since R -> R Q_l is a bijection of the group,
    #     (argmax_R <R, M_l Q_l^T>) Q_l = argmax_Q <Q, M_l>.
    ok_update = True
    for _ in range(500):
        d = int(rng.integers(3, 12))
        M = rng.normal(size=(d, d))
        Q_l = SignedPerm(rng.permutation(d), rng.choice([-1.0, 1.0], size=d))
        R = solve_signed_lap(M @ Q_l.matrix().T)               # PLeaS's increment
        ok_update &= np.allclose(R.matrix() @ Q_l.matrix(),    # composed
                                 solve_signed_lap(M).matrix())  # ours, directly
        ok_update &= abs(lap_value(M @ Q_l.matrix().T, SignedPerm(np.arange(d), np.ones(d)))
                         - frobenius(Q_l.matrix(), M)) < 1e-9   # A.diag().sum() = <Q_l, M_l>
    check("incremental (PLeaS) and absolute (ours) WM updates coincide", ok_update,
          "500 random cases")

    # --- NOT a divergence: PLeaS's composition rule --------------------
    ok_comp = True
    for _ in range(500):
        d = int(rng.integers(3, 12))
        oldP, newP = rng.permutation(d), rng.permutation(d)
        old_s, new_s = rng.choice([-1.0, 1.0], size=d), rng.choice([-1.0, 1.0], size=d)
        ok_comp &= np.allclose(
            _q_from_pair(oldP[newP], new_s * old_s[newP]),          # PLeaS's line
            _q_from_pair(newP, new_s) @ _q_from_pair(oldP, old_s),  # matrix product
        )
    check("(oldP[newP], new_s * old_s[newP]) == Q_new @ Q_old", ok_comp, "500 random cases")

    # --- divergence (2): cdist is not an equivalent criterion ----------
    d, N = 16, 200
    dif_cdist = same_sq = 0
    for _ in range(300):
        H, H_p = np.tanh(rng.normal(size=(d, N))), np.tanh(rng.normal(size=(d, N)))
        inner_c = H @ H_p.T
        diff = H[:, None, :] - H_p[None, :, :]
        cdist = -np.linalg.norm(diff, axis=2)                  # PLeaS's default
        cdist2 = -(diff ** 2).sum(2)
        dif_cdist += not np.array_equal(solve_lap(inner_c), solve_lap(cdist))
        same_sq += np.array_equal(solve_lap(inner_c), solve_lap(cdist2))
    check("LAP(-||.||^2) == LAP(<.,.>)  (both norm sums are permutation invariant)",
          same_sq == 300, f"{same_sq}/300")
    check("LAP(-||.||) != LAP(<.,.>)  (cdist is NOT an equivalent criterion)",
          dif_cdist > 0, f"differs in {dif_cdist}/300 cases")

    # --- divergence (1): pooling the pre-activation node ---------------
    dif_pool = 0
    for _ in range(300):
        Z, Z_p = rng.normal(size=(d, N)), rng.normal(size=(d, N))
        H, H_p = np.tanh(Z), np.tanh(Z_p)
        dif_pool += not np.array_equal(solve_lap(H @ H_p.T),
                                       solve_lap(Z @ Z_p.T + H @ H_p.T))
    check("LAP(ZZ'^T + HH'^T) != LAP(HH'^T) on unrelated networks",
          dif_pool > 0, f"differs in {dif_pool}/300 cases")

    # ... but the two agree in the exact-recovery regime, which is why the
    # rest of this file never notices the difference
    widths = [2, 12, 12, 1]
    L = 2
    theta = random_params(widths, rng)
    X = rng.normal(size=(120, 2))
    g0 = [random_element(widths[l], rng) for l in range(1, L + 1)]
    theta_p = act(theta, g0)
    H, H_p = hidden_activations(theta, X), hidden_activations(theta_p, X)
    ok_exact = True
    for l in range(1, L + 1):
        Q = q_matrices(theta, g0)[l]
        C_h = H[l] @ H_p[l].T
        C_pooled = C_h + (Q.T @ H[l]) @ ((Q.T @ H_p[l]).T)     # any equivariant feature
        a, b = solve_signed_lap(C_h), solve_signed_lap(C_pooled)
        ok_exact &= np.allclose(a.matrix(), b.matrix())
    check("...but they agree when theta' = g_0(theta) exactly", ok_exact)

    # --- divergence (3): truncating the matching set -------------------
    C_full = H[1] @ H_p[1].T
    C_trunc = H[1][:, :64] @ H_p[1][:, :64].T                  # 120 points -> 64
    check("truncating the matching set changes C_l",
          not np.allclose(C_full, C_trunc),
          f"max gap = {np.abs(C_full - C_trunc).max():.3e}")

    # --- divergence (5): float32 can flip a near-tie -------------------
    C = np.array([[1.0, 1.0 + 1e-9], [1.0 + 1e-9, 1.0]])
    check("float32 flips the LAP on a 1e-9 tie",
          not np.array_equal(solve_lap(C), solve_lap(C.astype(np.float32).astype(np.float64))),
          f"float64 -> {solve_lap(C)}, float32 -> "
          f"{solve_lap(C.astype(np.float32).astype(np.float64))}")

    # --- the fix for divergence (1): the node filter -------------------
    from equivalence import pre_activation_node_keys

    class _Ax:
        def __init__(self, key, axis): self.key, self.axis = key, axis

    state = [_Ax("linears.3.weight", 0), _Ax("linears.3.bias", 0), _Ax("linears.4.weight", 1)]
    node = [_Ax("linears_3", 1), _Ax("tanh_3", 1)]
    dropped = pre_activation_node_keys(state)
    kept = [a.key for a in node if a.key not in dropped]
    check("pre_activation_node_keys leaves only the activation node",
          kept == ["tanh_3"], f"drops {sorted(dropped)}, keeps {kept}")


# =====================================================================
# Final table: exact recovery rate
# =====================================================================

def table_recovery_rates(trials=6):
    print("\n--- Exact recovery rate (residual < 1e-9) ---")
    print(f"{'d':>4} {'L':>3} | {'AM unsigned':>14} {'AM signed':>14} "
          f"{'WM unsigned':>14} {'WM multistart':>14}")
    for d in (16, 64):
        for L in (2, 4):
            widths = [2] + [d] * L + [1]
            counts = [0, 0, 0, 0]
            for t in range(trials):
                rng = np.random.default_rng(1000 + t)
                theta = random_params(widths, rng)
                X = rng.normal(size=(150, 2))
                g0 = [random_element(widths[l], rng, signed=True) for l in range(1, L + 1)]
                theta_p = act(theta, g0)
                gs = [
                    activation_matching(theta, theta_p, X, signed=False),
                    activation_matching(theta, theta_p, X, signed=True),
                    weight_matching(theta, theta_p, signed=False, seed=t),
                    multistart_weight_matching(theta, theta_p, seed=t),
                ]
                for i, g in enumerate(gs):
                    if alignment_distance(theta, theta_p, g) < 1e-9:
                        counts[i] += 1
            print(f"{d:>4} {L:>3} | " + " ".join(f"{c:>8}/{trials:<5}" for c in counts))


if __name__ == "__main__":
    import sys
    import time

    suite = [
        test_conventions, test_group_law, test_invariance, test_sign_elimination,
        test_matching_matrix, test_uniform_flips, test_recovery,
        test_state_dict_roundtrip, test_backend_equivalence,
    ]
    for fn in suite:
        t0 = time.time()
        fn()
        print(f"        ({time.time() - t0:.2f} s)")

    if "--table" in sys.argv:
        t0 = time.time()
        table_recovery_rates()
        print(f"        ({time.time() - t0:.2f} s)")

    print(f"\n{'=' * 62}")
    print(f"  {sum(_results)}/{len(_results)} checks passed")
    print(f"{'=' * 62}")
    raise SystemExit(0 if all(_results) else 1)
