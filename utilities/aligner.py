"""
Re-basin alignment backed by `rebasin_from_scratch`: the permutable groups are
read off `layer_sizes` (one hidden layer = one group), a group element is the
explicit matrix Q_l = S_l P_l, and the action is the literal matrix product
W~_l = Q_l W_l Q_{l-1}^T.

Same interface as `utilities/aligner_pleas.py`, which does the same job through
PLeaS (see `utilities/README.md` for the deliberate differences).
Dense MLPs only: anything with convolutions, residual connections or
normalisation layers needs the PLeaS backend instead.

Everything runs on CPU in float64 numpy and the aligned dicts come back on CPU;
building a model from them copies to its device.
"""
import numpy as np

import libraries.deepxde as dde
from libraries.deepxde.backend import torch

from rebasin_from_scratch.matching import (
    alignment_distance,
    git_rebasin_am,
    git_rebasin_wm,
    identity_action,
    sign_rebasin_am,
    sign_rebasin_wm,
)
from rebasin_from_scratch.symmetry import (
    act,
    from_state_dict,
    sigma_tanh,
    to_state_dict,
)

from equations.cauchy_problem import CauchyProblem


# Numpy counterparts of the activations the aligner can evaluate. Both are odd,
# as the signed group requires.
ACTIVATIONS = {
    "tanh": sigma_tanh,
    "sin": np.sin,
}


class Aligner:
    """
    Base class for re-basin methods: given two sets of weights of the same
    architecture, finds the symmetry transform that maps one onto the other's
    basin, either by activation (AM) or weight distance (WM).
    """

    def __init__(
        self,
        problem: CauchyProblem,
        layer_sizes: list,
        activation: str,
        initialiser: str = None,
    ):
        if activation not in ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation '{activation}'; this aligner evaluates "
                f"the network in numpy and only knows {tuple(ACTIVATIONS)}."
            )
        self.problem = problem
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.initialiser = initialiser      # unused; kept for interface parity
        self.sigma = ACTIVATIONS[activation]


    def align_AM(
        self,
        theta: dict,
        theta_prime: dict,
        points,
    ) -> dict:
        """
        Aligns `theta_prime` with `theta` by matching their *activations*.

        Every layer is solved globally and independently on C_l = H_l H'_l^T:
        the candidate's activations are computed from the untransformed
        `theta_prime`, so there is no coordinate descent here.

        Args:
            theta: Reference state dict.
            theta_prime: State dict to bring into theta's basin.
            points: Tuple `(X_pde, X_bc, X_ic, u_ic)` as returned by a
                physics grid; `u_ic` is ignored. All points are used at once,
                which equals accumulating the correlations over batches.

        Returns:
            A copy of `theta_prime`, reindexed into theta's basin, on CPU.
        """
        X_pde, X_bc, X_ic, _ = points
        params = from_state_dict(theta)
        params_prime = from_state_dict(theta_prime)
        assert params.widths == list(self.layer_sizes), \
            f"State dict has widths {params.widths}, expected {list(self.layer_sizes)}."

        # Pooling the points the bare networks are fed...
        X = np.concatenate([block for block in (X_pde, X_bc, X_ic) if block is not None], axis=0)
        X = torch.tensor(X, dtype=dde.config.real(torch))
        with torch.no_grad():
            X = self.problem.embed_features(X)
        X = X.cpu().numpy().astype(np.float64)

        g = self.activation_matching(params, params_prime, X, sigma=self.sigma)

        like = {k: v.detach().cpu() for k, v in theta_prime.items()}
        return to_state_dict(act(params_prime, g), like=like)


    def align_WM(
        self,
        theta: dict,
        theta_prime: dict,
        max_iter: int = 100,
        seed: int = 0,
        verbose: bool = False,
        **kwargs,
    ) -> dict:
        """
        Aligns `theta_prime` with `theta` by matching their *weights*.

        Args:
            theta: Reference state dict.
            theta_prime: State dict to bring into theta's basin.
            max_iter: Max number of weight-matching sweeps per descent.
            seed: RNG seed for the order in which layers are visited.
            verbose: Whether to print the per-update gains (per-restart
                objectives for the multistart descent).
            **kwargs: Forwarded to the underlying matching routine, e.g.
                `pattern_budget` for `SignRebasin`.

        Returns:
            A copy of `theta_prime`, reindexed into theta's basin, on CPU.
        """
        params = from_state_dict(theta)
        params_prime = from_state_dict(theta_prime)
        assert params.widths == list(self.layer_sizes), \
            f"State dict has widths {params.widths}, expected {list(self.layer_sizes)}."

        g = self.weight_matching(
            params, params_prime,
            max_iter=max_iter, seed=seed, verbose=verbose, **kwargs,
        )

        like = {k: v.detach().cpu() for k, v in theta_prime.items()}
        return to_state_dict(act(params_prime, g), like=like)


    def alignment_distance(self, theta: dict, theta_prime: dict) -> float:
        """
        ||theta' - theta||, the residual an alignment is trying to shrink.

        Args:
            theta: Reference state dict.
            theta_prime: State dict to compare, aligned or not.

        Returns:
            The parameter-space distance between the two.
        """
        params_prime = from_state_dict(theta_prime)
        return alignment_distance(
            from_state_dict(theta), params_prime, identity_action(params_prime)
        )


class GitRebasin(Aligner):
    """
    Git Re-Basin (Ainsworth, Hayase & Srinivasa, 2023): exploits the
    permutation symmetry of a network's hidden units to permute one network
    into another's loss basin.
    """

    weight_matching = staticmethod(git_rebasin_wm)
    activation_matching = staticmethod(git_rebasin_am)


class SignRebasin(Aligner):
    """
    Sign Re-Basin: searches the hyperoctahedral group G_d = {-1,+1}^d x| P_d
    instead, which for odd activations is also a symmetry of the network.
    """

    ODD_ACTIVATIONS = ("tanh", "sin")

    weight_matching = staticmethod(sign_rebasin_wm)
    activation_matching = staticmethod(sign_rebasin_am)


    def __init__(
        self,
        problem: CauchyProblem,
        layer_sizes: list,
        activation: str,
        initialiser: str = None,
    ):
        if activation not in self.ODD_ACTIVATIONS:
            raise ValueError(
                f"SignRebasin requires an odd activation {self.ODD_ACTIVATIONS}, "
                f"got '{activation}'; sign flips are not symmetries of the "
                f"network otherwise (use GitRebasin instead)."
            )
        super().__init__(problem, layer_sizes, activation, initialiser)
