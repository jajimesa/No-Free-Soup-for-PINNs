"""
Re-basin alignment backed by PLeaS: the permutable groups are discovered by
tracing the network with `torch.fx` and union-find, and a group element is
stored as a pair of index/sign tensors applied with `index_select`.

Same interface as `utilities/aligner.py`, which does the same job from scratch
with explicit matrices.
"""
import functools

from collections.abc import Sequence
from copy import copy, deepcopy
from itertools import product
from typing import Union

from torch import nn

import libraries.deepxde as dde
from libraries.deepxde.backend import torch

from libraries.pleas.core.compiler import get_permutation_spec
from libraries.pleas.core.solvers import scipy_solve_lsa
from libraries.pleas.core.utils import apply_perm, PermutationSpec, StateDict
from libraries.pleas.methods.activation_matching import (
    activation_matching,
    build_cross_module,
    compute_matching_costs,
    cross_features_inner_product,
)
from libraries.pleas.methods.weight_matching import weight_matching

import numpy as np

from configuration.hyperparameters import BATCH_SIZE_ACTIVATION
from equations.cauchy_problem import CauchyProblem
from utilities.persistence import build_net


def _align_on_cpu(method):
    """
    Alignment core is SciPy LAP (CPU-bound) and PLeaS assumes CPU default
    device; keep GPU for training/prediction. Moves the method's state-dict
    arguments off the GPU and runs its body under a CPU default device, so
    the nets and cost matrices built inside are born on CPU. The aligned
    dicts come back on CPU; building a model from them copies to its device.
    """
    def _to_cpu(x):
        if isinstance(x, dict):
            return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in x.items()}
        if isinstance(x, list):
            return [_to_cpu(e) for e in x]
        return x

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        args = tuple(_to_cpu(a) for a in args)
        kwargs = {k: _to_cpu(v) for k, v in kwargs.items()}
        with torch.device("cpu"):
            return method(self, *args, **kwargs)

    return wrapper


class PleasAligner:
    """
    Base class for PLeaS-backed re-basin methods: given two sets of weights of
    the same architecture, finds the symmetry transform that maps one onto the
    other's basin, either by activation (AM) or weight distance (WM).
    """

    def __init__(
        self,
        problem: CauchyProblem,
        layer_sizes: list,
        activation: str,
        initialiser: str,
    ):
        self.problem = problem
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.initialiser = initialiser


    @_align_on_cpu
    def align_AM(
        self,
        theta: dict,
        theta_prime: dict,
        points,
        batch_size: int = BATCH_SIZE_ACTIVATION,
    ) -> dict:
        """
        Aligns `theta_prime` with `theta` by matching their *activations*.

        Args:
            theta: Reference state dict.
            theta_prime: State dict to bring into theta's basin.
            points: Tuple `(X_pde, X_bc, X_ic, u_ic)` as returned by a
                physics grid; `u_ic` is ignored.
            batch_size: Points per batch fed through both networks; the
                pooled points are rounded down to a whole number of batches.

        Returns:
            A copy of `theta_prime`, reindexed into theta's basin.
        """
        X_pde, X_bc, X_ic, _ = points
        reference_net = build_net(self.layer_sizes, self.activation, self.initialiser, theta)
        other_net = build_net(self.layer_sizes, self.activation, self.initialiser, theta_prime)
        spec = get_permutation_spec(reference_net, ((1, self.layer_sizes[0]),))

        # Preparing the dataloader for the matching function...
        X = np.concatenate([block for block in (X_pde, X_bc, X_ic) if block is not None], axis=0)
        num_batches = max(1, len(X) // batch_size)
        X = torch.tensor(X[:num_batches * batch_size], dtype=dde.config.real(torch))
        with torch.no_grad():
            X = self.problem.embed_features(X)
        dataset = torch.utils.data.TensorDataset(X, torch.zeros(len(X)))
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)

        perm = self.activation_matching(
            spec, reference_net, other_net, dataloader, num_batches=num_batches
        )

        return self.apply_perm(perm, spec, theta_prime, inplace=False)


    @_align_on_cpu
    def align_WM(
        self,
        theta: dict,
        theta_prime: dict,
        max_iter: int = 100,
        seed: int = 0,
        verbose: bool = False,
    ) -> dict:
        """
        Aligns `theta_prime` with `theta` by matching their *weights*.

        Args:
            theta: Reference state dict.
            theta_prime: State dict to bring into theta's basin.
            max_iter: Max number of weight-matching sweeps.
            seed: RNG seed for the order in which layers are visited.
            verbose: Whether to print the per-layer matching costs.

        Returns:
            A copy of `theta_prime`, reindexed into theta's basin.
        """
        reference_net = build_net(self.layer_sizes, self.activation, self.initialiser, theta)
        spec = get_permutation_spec(reference_net, ((1, self.layer_sizes[0]),))

        perm = self.weight_matching(
            spec, theta, theta_prime,
            max_iter=max_iter, seed=seed, verbose=verbose,
        )

        return self.apply_perm(perm, spec, theta_prime, inplace=False)


class GitRebasin(PleasAligner):
    """
    Git Re-Basin (Ainsworth, Hayase & Srinivasa, 2023): exploits the
    permutation symmetry of a network's hidden units to permute one network
    into another's loss basin.
    """

    weight_matching = staticmethod(weight_matching)
    activation_matching = staticmethod(activation_matching)
    apply_perm = staticmethod(apply_perm)


class SignRebasin(PleasAligner):
    """
    Sign Re-Basin: searches the hyperoctahedral group G_d = {-1,+1}^d x| P_d
    instead, which for odd activations is also a symmetry of the network.
    """

    ODD_ACTIVATIONS = ("tanh", "sin")
    SignedPermutation = dict  # dict[PermutationKey, tuple[torch.Tensor, torch.Tensor]]


    def __init__(
        self,
        problem: CauchyProblem,
        layer_sizes: list,
        activation: str,
        initialiser: str,
    ):
        if activation not in self.ODD_ACTIVATIONS:
            raise ValueError(
                f"SignRebasin requires an odd activation {self.ODD_ACTIVATIONS}, "
                f"got '{activation}'; sign flips are not symmetries of the "
                f"network otherwise (use GitRebasin instead)."
            )
        super().__init__(problem, layer_sizes, activation, initialiser)


    @staticmethod
    def _make_identity_signed_perm(spec: PermutationSpec) -> SignedPermutation:
        """
        Create an identity signed permutation for each axis in the specification.

        Args:
            spec (PermutationSpec): Permutation specification

        Returns:
            SignedPermutation: Identity (perm, signs) mapping
        """
        return {k: (torch.arange(pg.size), torch.ones(pg.size)) for k, pg in spec.items()}


    @staticmethod
    def _promote_perm(perm, spec: PermutationSpec) -> SignedPermutation:
        """
        Promote an unsigned Permutation to a SignedPermutation with all +1 signs.
        Signed permutations pass through unchanged.

        Args:
            perm (Union[Permutation, SignedPermutation]): Permutation to promote
            spec (PermutationSpec): Permutation specification

        Returns:
            SignedPermutation: Equivalent (perm, signs) mapping
        """
        promoted = {}
        for k, v in perm.items():
            if isinstance(v, tuple):
                promoted[k] = (v[0].clone(), v[1].clone())
            else:
                promoted[k] = (v.clone(), torch.ones(spec[k].size))
        return promoted


    @staticmethod
    def _solve_signed_lsa(A, lsa_solver=scipy_solve_lsa):
        """
        Solve the layerwise signed matching subproblem max_{Q in G_d} <Q, A>_F
        exactly (Sign-Rebasin, exact sign elimination): LAP on |A| plus
        closed-form sign recovery on the matched entries.

        Args:
            A (torch.Tensor): Score matrix, A[i, j] = affinity of reference unit i
                with candidate unit j. Must be linear in the candidate features.
            lsa_solver (callable, optional): LAP solver. Defaults to `scipy_solve_lsa`.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: `(newP, signs)` such that reference
            unit i is matched to candidate unit `newP[i]` with sign `signs[i]`
            (+1 on vanishing matched entries).
        """
        newP = lsa_solver(A.abs())
        signs = torch.sign(A[torch.arange(len(newP)), newP])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        return newP, signs


    @staticmethod
    def _apply_signed_perm(
        sperm: SignedPermutation,
        spec: PermutationSpec,
        state: Union[nn.Module, StateDict],
        inplace=False,
        skip_missing=True,
    ):
        """
        Apply a signed permutation to a model or state dictionary.

        Mirrors `core.utils.apply_perm`: each axis in a permutation group is
        reindexed with `perm` and then multiplied by `signs` along that same axis,
        which realises W -> Q W on fan-out axes and W -> W Q^T on fan-in axes for
        the signed permutation matrix Q = S P.

        Args:
            sperm (SignedPermutation): Signed permutation to apply
            spec (PermutationSpec): Permutation specification
            state (Union[nn.Module, StateDict]): Model or state dictionary to transform
            inplace (bool, optional): Whether to modify state in place. Defaults to False.
            skip_missing (bool, optional): Whether to skip missing keys. Defaults to True.

        Returns:
            Union[nn.Module, StateDict]: Transformed model or state dictionary
        """
        if isinstance(state, nn.Module):
            assert inplace == True
            state.load_state_dict(
                SignRebasin._apply_signed_perm(sperm, spec, state.state_dict(), inplace=inplace)
            )
            return state

        if not inplace:
            state = copy(state)

        for key, Ps in sperm.items():
            if Ps is None:
                continue

            P, s = Ps
            pg = spec[key]
            assert P.shape == (pg.size,) and s.shape == (pg.size,)
            for ax in pg.state:
                if skip_missing and ax.key not in state:
                    continue

                weight = state[ax.key]
                weight = torch.index_select(weight, ax.axis, P.to(weight.device))
                shape = [1] * weight.dim()
                shape[ax.axis] = -1
                state[ax.key] = weight * s.to(weight.device, weight.dtype).view(shape)

        return state


    @staticmethod
    def _alignment_objective(state_a: StateDict, state_b: StateDict) -> float:
        """
        Parameter-space inner product <theta, theta'> summed over the tensors
        both states share. Since the signed action is an isometry, maximising it
        over the symmetry group is equivalent to minimising ||g(theta') - theta||.

        Args:
            state_a (StateDict): Reference state dict.
            state_b (StateDict): (Aligned) candidate state dict.

        Returns:
            float: The inner product.
        """
        total = 0.0
        for key, w_a in state_a.items():
            if key not in state_b or not torch.is_floating_point(w_a):
                continue
            total += (w_a * state_b[key].to(w_a.device)).sum().item()
        return total


    @staticmethod
    def signed_weight_matching(
        spec: PermutationSpec,
        state_as: Union[StateDict, Sequence[StateDict]],
        state_bs: Union[StateDict, Sequence[StateDict]],
        max_iter=100,
        init_perm=None,
        inplace=False,
        skip_suffixes=("running_mean", "running_var"),
        skip_missing=True,
        lsa_solver=scipy_solve_lsa,
        cross_weights=cross_features_inner_product,
        verbose=True,
        seed=0,
        return_costs=False,
    ) -> SignedPermutation:
        """
        Signed weight matching (Sign-Rebasin, coordinate descent over the
        multi-layer hyperoctahedral group).

        Mirrors `weight_matching`, with each single-layer subproblem solved
        exactly over G_d via `solve_signed_lsa` instead of over P_d. The
        objective is non-decreasing along the descent and the loop stops after
        the first full sweep with no strict increase (a partial optimum).

        Layerwise-uniform sign flips act trivially on interior weight matrices
        and are invisible to these single-layer updates; use
        `signed_weight_matching_multistart` to also cover those directions.

        Args:
            spec (PermutationSpec): Permutation specification.
            state_as: Reference state dict(s).
            state_bs: Candidate state dict(s), matched onto the reference.
            max_iter (int, optional): Max number of sweeps. Defaults to 100.
            init_perm (optional): Initial (signed or unsigned) permutation; the
                descent starts from the candidate transformed by it.
            inplace (bool, optional): Whether to transform `state_bs` in place.
            skip_suffixes (tuple, optional): Parameter suffixes excluded from costs.
            skip_missing (bool, optional): Whether to skip keys missing from a state.
            lsa_solver (callable, optional): LAP solver. Defaults to scipy_solve_lsa.
            cross_weights (callable, optional): Similarity of weight slices; must be
                linear in the candidate slice (inner product) for exact sign
                elimination. Defaults to cross_features_inner_product.
            verbose (bool, optional): Whether to print per-update gains.
            seed (int, optional): RNG seed for the layer visiting order.
            return_costs (bool, optional): Whether to also return the final cost
                matrices per permutation group.

        Returns:
            SignedPermutation: `(perm, signs)` per permutation group; or
            `(SignedPermutation, costs)` if `return_costs`.
        """
        if isinstance(state_as, dict):
            state_as = [state_as]
        if isinstance(state_bs, dict):
            state_bs = [state_bs]

        assert len(state_as) == len(state_bs)

        if not inplace:
            state_bs = [copy(state_b) for state_b in state_bs]

        if init_perm is None:
            sperm = SignRebasin._make_identity_signed_perm(spec)
        else:
            sperm = SignRebasin._promote_perm(deepcopy(init_perm), spec)
            for state_b in state_bs:
                SignRebasin._apply_signed_perm(sperm, spec, state_b, inplace=True)

        perm_names = list(sperm.keys())
        device = next(iter(state_as[0].values())).device
        all_costs = {}
        rng = torch.Generator()
        rng.manual_seed(seed)

        with torch.no_grad():
            for iteration in range(max_iter):
                progress = False
                for p_ix in torch.randperm(len(perm_names), generator=rng):
                    p = perm_names[p_ix]
                    pg = spec[p]
                    n, axes = pg.size, pg.state
                    A = torch.zeros(n, n, device=device)
                    for ax in axes:
                        if ax.key.endswith(skip_suffixes):
                            continue
                        for state_a, state_b in zip(state_as, state_bs):
                            if skip_missing and not (
                                ax.key in state_a and ax.key in state_b
                            ):
                                continue
                            w_a, w_b = state_a[ax.key], state_b[ax.key]
                            A.add_(cross_weights(w_a, w_b, ax.axis))

                    assert A.norm() > 0
                    newP, new_s = SignRebasin._solve_signed_lsa(A, lsa_solver)

                    # The candidate already carries the transform found so far, so
                    # the current (identity) value is the plain diagonal; the
                    # signed optimum picks up the matched entries in absolute value.
                    oldL = A.diag().sum()
                    newL = A[torch.arange(n), newP].abs().sum()
                    progress = progress or newL > oldL + 1e-12
                    if verbose:
                        print(f"{iteration}/{p.key}:{p.axis}: {newL - oldL}")

                    # Composing (newP, new_s) on top of the current transform...
                    oldP, old_s = sperm[p]
                    sperm[p] = (oldP[newP], new_s * old_s[newP])
                    all_costs[p] = A
                    for state_b in state_bs:
                        SignRebasin._apply_signed_perm(
                            {p: (newP, new_s)}, spec, state_b, inplace=True
                        )

                if not progress:
                    break

            if return_costs:
                return sperm, all_costs
            return sperm


    @staticmethod
    def signed_weight_matching_multistart(
        spec: PermutationSpec,
        state_a: StateDict,
        state_b: StateDict,
        max_iter=100,
        pattern_budget=256,
        lsa_solver=scipy_solve_lsa,
        verbose=False,
        seed=0,
        return_objective=False,
    ) -> SignedPermutation:
        """
        Multistart signed weight matching (Sign-Rebasin).

        Layerwise-uniform sign flips leave every interior weight matrix unchanged,
        so the cold-started descent of `signed_weight_matching` can stall at the
        identity when the candidate is (close to) such a flip of the reference --
        the one family of partial optima that is systematic and invisible to
        single-layer updates. This wrapper restarts the descent from every
        layerwise sign pattern eta in {-1,+1}^L (all of them if 2^L <= budget,
        otherwise the identity and global-flip patterns plus random ones), crossed
        with {identity, terminal iterate of the *unsigned* descent} as the initial
        permutation, and returns the terminal iterate with the largest alignment
        objective <theta, g(theta')>. The result is therefore never worse than
        unsigned weight matching, and repairs every uniform flip in the battery
        exactly.

        Args:
            spec (PermutationSpec): Permutation specification.
            state_a (StateDict): Reference state dict.
            state_b (StateDict): Candidate state dict, matched onto the reference.
            max_iter (int, optional): Max sweeps per descent. Defaults to 100.
            pattern_budget (int, optional): Max number of sign patterns tried.
                Defaults to 256 (covers all patterns for L <= 8).
            lsa_solver (callable, optional): LAP solver. Defaults to scipy_solve_lsa.
            verbose (bool, optional): Whether to print each restart's objective.
            seed (int, optional): RNG seed (layer visiting order, random patterns).
            return_objective (bool, optional): Whether to also return the best
                objective value.

        Returns:
            SignedPermutation: The best terminal iterate; or
            `(SignedPermutation, float)` if `return_objective`.
        """
        keys = list(spec.keys())
        L = len(keys)

        # Terminal iterate of the unsigned descent, to inherit its progress...
        pi_star = weight_matching(
            spec, state_a, state_b,
            max_iter=max_iter, lsa_solver=lsa_solver, verbose=False, seed=seed,
        )

        # Sign-pattern battery: exhaustive if it fits the budget...
        if 2 ** L <= pattern_budget:
            patterns = [tuple(eta) for eta in product((1.0, -1.0), repeat=L)]
        else:
            rng = torch.Generator()
            rng.manual_seed(seed)
            patterns = [(1.0,) * L, (-1.0,) * L]
            seen = set(patterns)
            while len(patterns) < pattern_budget:
                eta = tuple(
                    (torch.randint(0, 2, (L,), generator=rng) * 2 - 1).float().tolist()
                )
                if eta not in seen:
                    seen.add(eta)
                    patterns.append(eta)

        identity = {k: torch.arange(spec[k].size) for k in keys}
        best_obj, best_sperm = -float("inf"), None
        for init_p in (identity, pi_star):
            for eta in patterns:
                init = {
                    k: (init_p[k].clone(), eta[i] * torch.ones(spec[k].size))
                    for i, k in enumerate(keys)
                }
                sperm = SignRebasin.signed_weight_matching(
                    spec, state_a, state_b,
                    max_iter=max_iter, init_perm=init, inplace=False,
                    lsa_solver=lsa_solver, verbose=False, seed=seed,
                )
                aligned = SignRebasin._apply_signed_perm(sperm, spec, state_b, inplace=False)
                obj = SignRebasin._alignment_objective(state_a, aligned)
                if verbose:
                    print(f"eta={eta} init={'pi*' if init_p is pi_star else 'id'}: {obj}")
                if obj > best_obj:
                    best_obj, best_sperm = obj, sperm

        if return_objective:
            return best_sperm, best_obj
        return best_sperm


    @staticmethod
    def signed_activation_matching(
        spec: PermutationSpec,
        model1: nn.Module,
        model2: nn.Module,
        dataloader,
        num_batches=1000,
        cross_features=cross_features_inner_product,
        lsa_solver=scipy_solve_lsa,
        output_costs=False,
    ) -> SignedPermutation:
        """
        Signed activation matching (Sign-Rebasin).

        Mirrors `activation_matching`: accumulates per-layer cross-correlation
        matrices C = H H'^T between the two models' hidden activations on the
        given data, then solves each layer exactly over G_d via `solve_signed_lsa`.

        Args:
            spec (PermutationSpec): Specification of permutable axes in the networks.
            model1 (nn.Module): Reference model.
            model2 (nn.Module): Model to be matched onto model1.
            dataloader (DataLoader): DataLoader providing input batches.
            num_batches (int, optional): Number of batches to process. Defaults to 1000.
            cross_features (callable, optional): Similarity of activations; must be
                linear in model2's features (inner product) for exact sign
                elimination -- `cross_features_cdist` is NOT valid here.
                Defaults to cross_features_inner_product.
            lsa_solver (callable, optional): LAP solver. Defaults to scipy_solve_lsa.
            output_costs (bool, optional): Whether to return cost matrices.

        Returns:
            SignedPermutation or tuple: Signed permutation mapping, or
            `(signed permutation, costs)` if `output_costs`.
        """
        if cross_features is not cross_features_inner_product:
            raise ValueError(
                "signed_activation_matching requires an inner-product similarity: "
                "the exact sign elimination needs a score linear in model2's "
                "features (cross_features_cdist is not)."
            )

        axes = [ax for pg in spec.values() for ax in pg.node]
        gm_cross = build_cross_module(model1, model2, axes, cross_features)
        costs = compute_matching_costs(spec, gm_cross, dataloader, num_batches)
        sperm = {k: SignRebasin._solve_signed_lsa(v, lsa_solver) for k, v in costs.items()}
        if output_costs:
            return sperm, costs

        return sperm


    weight_matching = signed_weight_matching_multistart
    activation_matching = signed_activation_matching
    apply_perm = _apply_signed_perm
