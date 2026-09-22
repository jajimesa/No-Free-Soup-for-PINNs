"""
Recovery of the re-basin transformation from the checkpoints it produced.

`pipeline/cooking/git_rebasin.py` and `sign_rebasin.py` persist every aligned
state dict but not the group element they applied. Both actions (see
`libraries/pleas/core/utils.py::apply_perm` and
`utilities/aligner_pleas.py::_apply_signed_perm`) are an `index_select` followed
by a multiplication by +-1, so no arithmetic takes place and the element is
recoverable bit for bit from the pair (original, aligned).
"""
import torch


def _hidden_layer_count(state: dict) -> int:
    """
    Number of permutable layers of a state dict, i.e. every linear layer but
    the output one, whose units are pinned by the problem.
    """
    n_linear = 0
    for key in state:
        if key.endswith(".weight"):
            n_linear += 1
    return n_linear - 1


def _canonical(row):
    """
    Canonical representative of a row under a global sign flip.

    Returns:
        (key, sign): `key` is the row scaled so that its first non-zero entry
        is positive, hashable; `sign` is the scaling that was applied. Python
        floats are used rather than raw bytes so that -0.0 and 0.0 hash and
        compare as the same entry, which they are.
    """
    values = row.tolist()
    sign = 1.0
    for value in values:
        if value > 0.0:
            break
        if value < 0.0:
            sign = -1.0
            break

    if sign < 0.0:
        flipped = []
        for value in values:
            flipped.append(-value)
        values = flipped

    return tuple(values), sign


def _match_rows(reference, aligned):
    """
    Matches each row of `aligned` to the row of `reference` it came from,
    allowing a global sign flip per row.

    Args:
        reference: Rows of the original layer, already reindexed on its fan-in
            axis by the previous layer's element.
        aligned: Rows of the aligned layer.

    Returns:
        (perm, signs, n_ambiguous), or (None, None, n_ambiguous) if some row of
        `aligned` has no counterpart. `n_ambiguous` counts rows of `reference`
        that share a canonical form with another one, where the assignment is
        not unique (every choice acts the same way).
    """
    buckets = {}
    for index in range(reference.shape[0]):
        key, sign = _canonical(reference[index])
        if key not in buckets:
            buckets[key] = []
        buckets[key].append((index, sign))

    n_ambiguous = 0
    for key in buckets:
        if len(buckets[key]) > 1:
            n_ambiguous += len(buckets[key])

    perm = torch.empty(aligned.shape[0], dtype=torch.long, device=reference.device)
    signs = torch.ones(aligned.shape[0], dtype=reference.dtype, device=reference.device)
    for index in range(aligned.shape[0]):
        key, sign_aligned = _canonical(aligned[index])
        if key not in buckets or not buckets[key]:
            return None, None, n_ambiguous
        source, sign_reference = buckets[key].pop()
        perm[index] = source
        signs[index] = sign_aligned * sign_reference

    return perm, signs, n_ambiguous


def apply_recovered(theta: dict, layers: list) -> dict:
    """
    Applies a recovered element back to `theta`, the way the cooking scripts
    applied the original one.

    Args:
        theta: Original state dict.
        layers: One (perm, signs) pair per hidden layer.

    Returns:
        A new state dict, on CPU.
    """
    rebuilt = {}
    for key, value in theta.items():
        rebuilt[key] = value.cpu()

    for layer in range(len(layers)):
        perm, signs = layers[layer]
        weight = rebuilt[f"linears.{layer}.weight"]
        if layer > 0:
            perm_previous, signs_previous = layers[layer - 1]
            weight = torch.index_select(weight, 1, perm_previous) * signs_previous.view(1, -1)
        rebuilt[f"linears.{layer}.weight"] = torch.index_select(weight, 0, perm) * signs.view(-1, 1)
        bias = rebuilt[f"linears.{layer}.bias"]
        rebuilt[f"linears.{layer}.bias"] = torch.index_select(bias, 0, perm) * signs

    perm_last, signs_last = layers[-1]
    output_key = f"linears.{len(layers)}.weight"
    rebuilt[output_key] = torch.index_select(rebuilt[output_key], 1, perm_last) * signs_last.view(1, -1)

    return rebuilt


def recover_signed_permutation(theta: dict, theta_aligned: dict) -> tuple:
    """
    Recovers the signed permutation that `pipeline/cooking/git_rebasin.py` or
    `sign_rebasin.py` applied to `theta` to produce `theta_aligned`.

    Walks the layers front to back: the fan-in axis of layer l carries the
    element of layer l-1, so it is undone first and the rows are then matched
    up to a sign. The result is checked by applying it back and demanding exact
    equality on every tensor, the output layer included.

    Args:
        theta: Original state dict, as loaded by `persistence.load_state_dict`.
        theta_aligned: Its aligned copy, from `fnames.aligned_ckpt`.

    Returns:
        (layers, status, n_ambiguous): `layers` is one (perm, signs) pair per
        hidden layer; `status` is "exact" or "mismatch" (a mismatch usually
        means `theta` is not the checkpoint the alignment actually ran on).
    """
    n_hidden = _hidden_layer_count(theta)

    layers = []
    n_ambiguous = 0
    perm_previous, signs_previous = None, None
    for layer in range(n_hidden):
        weight = theta[f"linears.{layer}.weight"].cpu()
        bias = theta[f"linears.{layer}.bias"].cpu()
        if perm_previous is not None:
            weight = torch.index_select(weight, 1, perm_previous) * signs_previous.view(1, -1)
        reference = torch.cat([weight, bias.unsqueeze(1)], dim=1)

        aligned = torch.cat([
            theta_aligned[f"linears.{layer}.weight"].cpu(),
            theta_aligned[f"linears.{layer}.bias"].cpu().unsqueeze(1),
        ], dim=1)

        perm, signs, ambiguous = _match_rows(reference, aligned)
        n_ambiguous += ambiguous
        if perm is None:
            return layers, "mismatch", n_ambiguous

        layers.append((perm, signs))
        perm_previous, signs_previous = perm, signs

    rebuilt = apply_recovered(theta, layers)
    for key, value in theta_aligned.items():
        if key not in rebuilt or not torch.equal(rebuilt[key], value.cpu()):
            return layers, "mismatch", n_ambiguous

    return layers, "exact", n_ambiguous


def identity_stats(layers: list) -> dict:
    """
    How far a recovered element sits from the identity.

    Args:
        layers: One (perm, signs) pair per hidden layer.

    Returns:
        A dict with `units_total`, `units_fixed` and `signs_flipped` summed over
        the layers, plus the per-layer lists `units_fixed_by_layer` and
        `signs_flipped_by_layer`.
    """
    units_total = 0
    units_fixed = 0
    signs_flipped = 0
    units_fixed_by_layer = []
    signs_flipped_by_layer = []

    for perm, signs in layers:
        fixed = int((perm == torch.arange(len(perm), device=perm.device)).sum())
        flipped = int((signs < 0).sum())
        units_total += len(perm)
        units_fixed += fixed
        signs_flipped += flipped
        units_fixed_by_layer.append(fixed)
        signs_flipped_by_layer.append(flipped)

    return {
        "units_total": units_total,
        "units_fixed": units_fixed,
        "signs_flipped": signs_flipped,
        "units_fixed_by_layer": units_fixed_by_layer,
        "signs_flipped_by_layer": signs_flipped_by_layer,
    }
