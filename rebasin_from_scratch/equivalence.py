from __future__ import annotations

import numpy as np


PINNED_ORDER_PATCH = """
To pin the layer visiting order (divergence 4), replace in both descents

    libraries/pleas/methods/weight_matching.py, weight_matching:
    utilities/aligner_pleas.py, SignRebasin.signed_weight_matching:

        for p_ix in torch.randperm(len(perm_names), generator=rng):

    by

        order = (torch.randperm(len(perm_names), generator=rng)
                 if seed is not None else torch.arange(len(perm_names)))
        for p_ix in order:

and call with seed=None; then do the same in
rebasin_from_scratch/matching.py::weight_matching:

        layers = (rng.permutation(np.arange(1, L + 1))
                  if seed is not None else np.arange(1, L + 1))
"""


# =====================================================================
# The fix for divergence (1)
# =====================================================================

def pre_activation_node_keys(state_axes) -> set:
    """
    Names of the traced nodes that carry the PRE-activations of a permutation
    group, derived from its state axes: the state key 'linears.3.weight'
    belongs to the module `linears.3`, whose `torch.fx` node is named
    'linears_3'.

    Pure string manipulation, so it is testable without torch.

    Args:
        state_axes: Iterable of `Axis` (or anything with a `.key` attribute).

    Returns:
        The set of node names to drop from the group.
    """
    return {ax.key.rsplit(".", 1)[0].replace(".", "_") for ax in state_axes}


def activation_only_spec(spec):
    """
    Restricts every permutation group's `node` set to the POST-activation axes,
    so that `compute_matching_costs` builds C_l = H_l H'_l^T instead of
    Z_l Z'_l^T + H_l H'_l^T.

    Args:
        spec: A `PermutationSpec` from `pleas.core.compiler.get_permutation_spec`.

    Returns:
        A new spec with the same groups and the pre-activation node axes removed.
    """
    from libraries.pleas.core.utils import PermutationGroup

    out = {}
    for key, pg in spec.items():
        node = {ax for ax in pg.node if ax.key not in pre_activation_node_keys(pg.state)}
        assert node, f"group {key}: no activation node left, check the trace"
        out[key] = PermutationGroup(pg.size, pg.state, node)
    return out


def report_spec(spec, title="permutation spec"):
    """Prints each group's state and node axes; settles divergence (1) by eye."""
    print(f"\n--- {title} ---")
    for key, pg in spec.items():
        print(f"  group {key}  size={pg.size}")
        print(f"    state: {sorted(str(a) for a in pg.state)}")
        print(f"    node : {sorted(str(a) for a in pg.node)}")


# =====================================================================
# Side-by-side comparison
# =====================================================================

def _matrix_from(pi, eps):
    """(P, s) pair of PLeaS -> the matrix Q = S P, for comparison."""
    d = len(pi)
    Q = np.zeros((d, d))
    for i in range(d):
        Q[i, int(pi[i])] = float(eps[i])
    return Q


def compare(layer_sizes=(2, 8, 8, 8, 1), n_points=64, seed=0, signed=True):
    """
    Runs both back ends on the same random pair of networks and reports, per
    layer, whether the cost matrices and the resulting Q agree -- first with the
    stock settings, then with the four fixes applied.

    Args:
        layer_sizes: Architecture, `[d_0, ..., d_{L+1}]`.
        n_points: Size of the matching set.
        seed: RNG seed for the networks and the matching points.
        signed: Whether to compare Sign Re-Basin (True) or Git Re-Basin (False).

    Returns:
        None; prints the report.
    """
    import torch

    import libraries.deepxde as dde
    dde.config.set_default_float("float64")                      # divergence (5)

    from libraries.pleas.core.compiler import get_permutation_spec
    from libraries.pleas.methods.activation_matching import (
        activation_matching as pleas_am,
        build_cross_module, compute_matching_costs,
        cross_features_inner_product,
    )
    from utilities.aligner_pleas import SignRebasin as PleasSignRebasin
    from utilities.persistence import build_net

    from .symmetry import act, distance, hidden_activations, from_state_dict
    from .matching import activation_matching, cross_correlation

    rng = np.random.default_rng(seed)
    L = len(layer_sizes) - 2

    # --- a random pair of networks, as state dicts -------------------
    def random_state_dict():
        sd = {}
        for i in range(len(layer_sizes) - 1):
            d_out, d_in = layer_sizes[i + 1], layer_sizes[i]
            sd[f"linears.{i}.weight"] = torch.tensor(
                rng.normal(size=(d_out, d_in)) / np.sqrt(d_in), dtype=torch.float64)
            sd[f"linears.{i}.bias"] = torch.tensor(
                0.3 * rng.normal(size=d_out), dtype=torch.float64)
        return sd

    theta, theta_p = random_state_dict(), random_state_dict()
    X = rng.normal(size=(n_points, layer_sizes[0]))

    net = build_net(list(layer_sizes), "tanh", "Glorot normal", theta)
    net_p = build_net(list(layer_sizes), "tanh", "Glorot normal", theta_p)
    spec = get_permutation_spec(net, ((1, layer_sizes[0]),))
    report_spec(spec, "spec as PLeaS builds it")

    # --- the cost matrices, side by side -----------------------------
    Xt = torch.tensor(X, dtype=torch.float64)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xt, torch.zeros(len(Xt))),
        batch_size=len(Xt), shuffle=False,                       # divergence (3)
    )

    params, params_p = from_state_dict(theta), from_state_dict(theta_p)
    H, H_p = hidden_activations(params, X), hidden_activations(params_p, X)
    ours = [None] + [cross_correlation(H[l], H_p[l]) for l in range(1, L + 1)]

    for label, sp in (("stock spec", spec), ("activation-only spec", activation_only_spec(spec))):
        axes = [ax for pg in sp.values() for ax in pg.node]
        gm = build_cross_module(net, net_p, axes, cross_features_inner_product)
        costs = compute_matching_costs(sp, gm, loader, 1)
        print(f"\n--- AM cost matrices: PLeaS ({label}) vs ours ---")
        for l, (key, C) in enumerate(costs.items(), start=1):
            C = C.detach().cpu().numpy()
            gap = np.abs(C - ours[l]).max() / max(np.abs(ours[l]).max(), 1e-30)
            print(f"  layer {l} ({key}): max relative gap = {gap:.3e}"
                  f"   {'IDENTICAL' if gap < 1e-10 else 'DIFFERENT'}")

    # --- the resulting alignments ------------------------------------
    print("\n--- resulting alignment ---")
    g_ours = activation_matching(params, params_p, X, signed=signed)
    d_ours = distance(act(params_p, g_ours), params)

    aligner = PleasSignRebasin(None, list(layer_sizes), "tanh", "Glorot normal")
    sperm = aligner.signed_activation_matching(
        activation_only_spec(spec), net, net_p, loader, num_batches=1)
    Q_pleas = [_matrix_from(p.numpy(), s.numpy()) for p, s in sperm.values()]
    agree = all(np.allclose(Q_pleas[l - 1], g_ours[l - 1].matrix()) for l in range(1, L + 1))

    aligned = aligner.apply_signed_perm(sperm, spec, theta_p, inplace=False)
    d_pleas = distance(from_state_dict(aligned), params)

    print(f"  ours  : ||g(theta')-theta|| = {d_ours:.6f}")
    print(f"  PLeaS : ||g(theta')-theta|| = {d_pleas:.6f}")
    print(f"  same Q on every layer: {agree}")

    # for reference: the unsigned PLeaS default, divergence (2)
    perm_cdist = pleas_am(spec, net, net_p, loader, num_batches=1)
    perm_inner = pleas_am(spec, net, net_p, loader, num_batches=1,
                          cross_features=cross_features_inner_product)
    same = all(np.array_equal(perm_cdist[k].numpy(), perm_inner[k].numpy()) for k in perm_cdist)
    print(f"  unsigned AM: cdist and inner-product criteria agree: {same}")


if __name__ == "__main__":
    compare()
    print(PINNED_ORDER_PATCH)
