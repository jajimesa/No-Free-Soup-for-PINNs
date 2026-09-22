from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# =====================================================================
# 1. Permutation, sign and signed permutation matrices
# =====================================================================

def permutation_matrix(pi: np.ndarray) -> np.ndarray:
    """
    P_{ij} = delta_{i, pi(j)}. Built entry by entry.

        >>> permutation_matrix(np.array([1, 2, 0]))   # pi(0)=1, pi(1)=2, pi(2)=0
        array([[0., 0., 1.],
               [1., 0., 0.],
               [0., 1., 0.]])

    Args:
        pi: Permutation, 0-indexed, with `pi[j] = pi(j)`.

    Returns:
        The (d, d) permutation matrix P.
    """
    d = len(pi)
    P = np.zeros((d, d))
    for j in range(d):
        for i in range(d):
            if i == pi[j]:
                P[i, j] = 1.0
    return P


def sign_matrix(eps: np.ndarray) -> np.ndarray:
    """
    S = diag(eps_1, ..., eps_d).

    Args:
        eps: Sign vector in {-1,+1}^d.

    Returns:
        The (d, d) diagonal sign matrix S.
    """
    d = len(eps)
    S = np.zeros((d, d))
    for i in range(d):
        S[i, i] = float(eps[i])
    return S


def invert_permutation(pi: np.ndarray) -> np.ndarray:
    """
    pi^{-1}, with `pi_inv[pi[j]] = j`.

    Args:
        pi: Permutation, 0-indexed.

    Returns:
        The inverse permutation, same convention.
    """
    d = len(pi)
    pi_inv = np.empty(d, dtype=int)
    for j in range(d):
        pi_inv[pi[j]] = j
    return pi_inv


def permute_signs(pi: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """
    Action of P_d on (Z/2Z)^d:   (pi . xi)_i = eps_{pi^{-1}(i)}.

    This is the action that shows up in the group composition law and in the
    matrix identity  P S(xi) = S(pi . xi) P.

    Args:
        pi: Permutation, 0-indexed.
        xi: Sign vector in {-1,+1}^d.

    Returns:
        The permuted sign vector pi . xi.
    """
    d = len(pi)
    out = np.empty(d)
    pi_inv = invert_permutation(pi)
    for i in range(d):
        out[i] = xi[pi_inv[i]]
    return out


@dataclass
class SignedPerm:
    """
    An element g = (xi, pi) of the hyperoctahedral group G_d = (Z/2Z)^d x| P_d.

    Attributes:
        pi: Integer array, `pi[j] = pi(j)`.
        eps: Array of +-1, `eps[i] = eps_i`.

    Associated matrix: Q = S P, with Q_{ij} = eps_i delta_{i, pi(j)}.
    """

    pi: np.ndarray
    eps: np.ndarray

    def __post_init__(self):
        self.pi = np.asarray(self.pi, dtype=int)
        self.eps = np.asarray(self.eps, dtype=float)
        assert self.pi.shape == self.eps.shape
        assert sorted(self.pi.tolist()) == list(range(len(self.pi))), "pi is not a permutation"
        assert np.all(np.abs(self.eps) == 1.0), "eps is not in {-1,+1}^d"

    @property
    def d(self) -> int:
        return len(self.pi)

    # --- matrices ----------------------------------------------------
    def P(self) -> np.ndarray:
        return permutation_matrix(self.pi)

    def S(self) -> np.ndarray:
        return sign_matrix(self.eps)

    def matrix(self) -> np.ndarray:
        """Q = S P."""
        return self.S() @ self.P()

    # --- group structure ---------------------------------------------
    def compose(self, other: "SignedPerm") -> "SignedPerm":
        """
        (xi, pi) . (zeta, rho) = (xi (*) (pi . zeta),  pi o rho)

        where (*) is the Hadamard product. Equivalent to Q_self @ Q_other.

        Args:
            other: Right factor of the composition.

        Returns:
            The composed element of G_d.
        """
        d = self.d
        pi_o_rho = np.empty(d, dtype=int)
        for j in range(d):
            pi_o_rho[j] = self.pi[other.pi[j]]           # (pi o rho)(j) = pi(rho(j))

        pi_dot_zeta = permute_signs(self.pi, other.eps)
        new_eps = np.empty(d)
        for i in range(d):
            new_eps[i] = self.eps[i] * pi_dot_zeta[i]     # Hadamard product

        return SignedPerm(pi_o_rho, new_eps)

    def inverse(self) -> "SignedPerm":
        """
        (xi, pi)^{-1} = (pi^{-1} . xi, pi^{-1}).  Equivalent to Q^T.

        Returns:
            The inverse element of G_d.
        """
        pi_inv = invert_permutation(self.pi)
        return SignedPerm(pi_inv, permute_signs(pi_inv, self.eps))


def identity_element(d: int) -> SignedPerm:
    """
    e = (xi^+, id), with xi^+ = (+1,...,+1). Its matrix is I_d.

    Args:
        d: Degree of the group.

    Returns:
        The identity of G_d.
    """
    return SignedPerm(np.arange(d), np.ones(d))


# =====================================================================
# 2. Parameters and multi-layer action
# =====================================================================

@dataclass
class Params:
    """
    theta = (W_1, b_1, ..., W_L, b_L, W_{L+1}, b_{L+1}).

    Attributes:
        W: `[None, W_1, ..., W_{L+1}]`, `W[l]` of shape (d_l, d_{l-1}).
        b: `[None, b_1, ..., b_{L+1}]`, `b[l]` of shape (d_l,).

    The `None` padding aligns the Python index with the notation.
    """

    W: list
    b: list

    def __post_init__(self):
        assert self.W[0] is None and self.b[0] is None
        assert len(self.W) == len(self.b)

    @property
    def L(self) -> int:
        """Number of HIDDEN layers."""
        return len(self.W) - 2

    @property
    def widths(self) -> list:
        """[d_0, d_1, ..., d_{L+1}]."""
        d = [self.W[1].shape[1]]
        for l in range(1, self.L + 2):
            d.append(self.W[l].shape[0])
        return d


def q_matrices(theta: Params, g: list) -> list:
    """
    List [Q_0, Q_1, ..., Q_L, Q_{L+1}] under the paper's conventions:

        Q_0     = I_{d_0}       (the input layer is not permuted)
        Q_l     = S_l P_l       for l = 1, ..., L      (given by g)
        Q_{L+1} = I_{d_{L+1}}   (the output layer is not permuted)

    Q_{L+1} is not an optimisation variable: it is a bookkeeping device that
    unifies the update of the last hidden layer.

    Args:
        theta: Parameters, used for the widths only.
        g: List of `L` `SignedPerm`, one per hidden layer.

    Returns:
        The L+2 matrices Q_0, ..., Q_{L+1}.
    """
    L = theta.L
    d = theta.widths
    assert len(g) == L, f"g must have L={L} elements, it has {len(g)}"

    Q = [np.eye(d[0])]
    for l in range(1, L + 1):
        assert g[l - 1].d == d[l], f"g[{l-1}] has degree {g[l-1].d}, expected {d[l]}"
        Q.append(g[l - 1].matrix())
    Q.append(np.eye(d[L + 1]))
    return Q


def act(theta: Params, g: list) -> Params:
    """
    Multi-layer signed action, as written:

        W~_l = Q_l W_l Q_{l-1}^T        l = 1, ..., L+1
        b~_l = Q_l b_l

    (for l = L+1 this gives W~_{L+1} = W_{L+1} Q_L^T and b~_{L+1} = b_{L+1},
    because Q_{L+1} = I.)

    Args:
        theta: Parameters to transform.
        g: List of `L` `SignedPerm`, one per hidden layer.

    Returns:
        A fresh `Params` holding g(theta).
    """
    L = theta.L
    Q = q_matrices(theta, g)

    W_new = [None]
    b_new = [None]
    for l in range(1, L + 2):
        W_new.append(Q[l] @ theta.W[l] @ Q[l - 1].T)
        b_new.append(Q[l] @ theta.b[l])

    return Params(W_new, b_new)


def uniform_flip(theta: Params, eta: np.ndarray) -> list:
    """
    Element g_eta of the Lemma (Layerwise-uniform sign flips): identity
    permutations and Q_l = eta_l I_{d_l}. Under its action,

        W~_l = eta_l eta_{l-1} W_l,   b~_l = eta_l b_l,   W~_{L+1} = eta_L W_{L+1}

    with eta_0 = 1. In particular, for the global flip eta = (-1,...,-1) EVERY
    interior matrix W_2, ..., W_L is left UNCHANGED: that is the blind spot of
    single-layer coordinate descent.

    Args:
        theta: Parameters, used for the widths only.
        eta: Per-layer signs, `eta[l-1] = eta_l` for l = 1, ..., L.

    Returns:
        The list of `L` `SignedPerm` realising g_eta.
    """
    d = theta.widths
    return [
        SignedPerm(np.arange(d[l]), float(eta[l - 1]) * np.ones(d[l]))
        for l in range(1, theta.L + 1)
    ]


# =====================================================================
# 3. Forward pass and hidden activations
# =====================================================================

def sigma_tanh(Z):
    return np.tanh(Z)


def forward(theta: Params, X: np.ndarray, sigma=sigma_tanh) -> np.ndarray:
    """
    u_theta evaluated at X.

    Args:
        theta: Parameters.
        X: Input points, shape (N, d_0).
        sigma: Activation, applied elementwise.

    Returns:
        The output, shape (N, d_{L+1}).
    """
    L = theta.L
    H = X.T                                                  # (d_0, N)
    for l in range(1, L + 1):
        Z = theta.W[l] @ H + theta.b[l][:, None]
        H = sigma(Z)
    return (theta.W[L + 1] @ H + theta.b[L + 1][:, None]).T


def hidden_activations(theta: Params, X: np.ndarray, sigma=sigma_tanh) -> list:
    """
    Hidden activations of every layer, column n of H_l being h_l(x_n). This is
    exactly the matrix H_l of the paper.

    Args:
        theta: Parameters.
        X: Input points, shape (N, d_0).
        sigma: Activation, applied elementwise.

    Returns:
        `[None, H_1, ..., H_L]`, with H_l of shape (d_l, N).
    """
    L = theta.L
    H_all = [None]
    H = X.T
    for l in range(1, L + 1):
        Z = theta.W[l] @ H + theta.b[l][:, None]
        H = sigma(Z)
        H_all.append(H)
    return H_all


# =====================================================================
# 4. Inner products, norms and distances in parameter space
# =====================================================================

def frobenius(A: np.ndarray, B: np.ndarray) -> float:
    """
    <A, B>_F = sum_{ij} A_ij B_ij = tr(A^T B). Works for vectors too.

    Args:
        A: First array.
        B: Second array, same shape.

    Returns:
        The Frobenius inner product.
    """
    return float(np.sum(A * B))


def inner(theta: Params, theta_p: Params) -> float:
    """
    <theta, theta'> summed over every block.

    Args:
        theta: First parameters.
        theta_p: Second parameters, same widths.

    Returns:
        The parameter-space inner product.
    """
    total = 0.0
    for l in range(1, theta.L + 2):
        total += frobenius(theta.W[l], theta_p.W[l])
        total += frobenius(theta.b[l], theta_p.b[l])
    return total


def norm(theta: Params) -> float:
    """||theta||."""
    return float(np.sqrt(inner(theta, theta)))


def distance(theta: Params, theta_p: Params) -> float:
    """
    ||theta - theta'||.

    Args:
        theta: First parameters.
        theta_p: Second parameters, same widths.

    Returns:
        The Euclidean distance in parameter space.
    """
    total = 0.0
    for l in range(1, theta.L + 2):
        total += float(np.sum((theta.W[l] - theta_p.W[l]) ** 2))
        total += float(np.sum((theta.b[l] - theta_p.b[l]) ** 2))
    return float(np.sqrt(total))


# =====================================================================
# 5. Adapters: deepxde state dict <-> Params
# =====================================================================

def from_state_dict(state: dict, n_linear: int = None) -> Params:
    """
    Converts a `dde.nn.FNN` state dict into `Params`.

    Args:
        state: State dict with keys 'linears.{i}.weight' and
            'linears.{i}.bias', i = 0, ..., L. Torch tensors or numpy arrays.
        n_linear: Number of linear layers; inferred from the keys if omitted.

    Returns:
        The same weights as `Params`, with indices l = i + 1.
    """
    def to_np(x):
        if hasattr(x, "detach"):
            return x.detach().cpu().numpy().astype(np.float64)
        return np.asarray(x, dtype=np.float64)

    if n_linear is None:
        idx = sorted(
            int(k.split(".")[1]) for k in state if k.endswith(".weight")
        )
        n_linear = len(idx)
        assert idx == list(range(n_linear)), f"non-contiguous layer indices: {idx}"

    W = [None]
    b = [None]
    for i in range(n_linear):
        W.append(to_np(state[f"linears.{i}.weight"]))
        b.append(to_np(state[f"linears.{i}.bias"]))
    return Params(W, b)


def to_state_dict(theta: Params, like: dict = None) -> dict:
    """
    Inverse of `from_state_dict`.

    Args:
        theta: Parameters to serialise.
        like: Original state dict; if given, its tensor type, dtype and
            device are respected.

    Returns:
        A state dict with `dde.nn.FNN` keys; numpy arrays if `like` is None.
    """
    out = {}
    for l in range(1, theta.L + 2):
        out[f"linears.{l-1}.weight"] = theta.W[l]
        out[f"linears.{l-1}.bias"] = theta.b[l]

    if like is None:
        return out

    import torch  # only if actually needed
    return {
        k: torch.as_tensor(v, dtype=like[k].dtype, device=like[k].device)
        for k, v in out.items()
    }
