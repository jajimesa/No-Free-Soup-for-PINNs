"""
rebasin_from_scratch
====================

Git Re-Basin and Sign Re-Basin implemented from scratch with explicit
permutation and sign matrices, without PLeaS, torch.fx or union-find.
Only dependencies: numpy and scipy.optimize.linear_sum_assignment.

See README.md for the map between the code and the equations of
sign_rebasin.tex.
"""

from .symmetry import (                                            # noqa: F401
    Params, SignedPerm,
    permutation_matrix, sign_matrix, invert_permutation, permute_signs,
    identity_element,
    q_matrices, act, uniform_flip,
    forward, hidden_activations,
    frobenius, inner, norm, distance,
    from_state_dict, to_state_dict,
    sigma_tanh,
)
from .matching import (                                            # noqa: F401
    solve_lap, solve_signed_lap, lap_value,
    cross_correlation, matching_matrix,
    activation_matching, weight_matching, multistart_weight_matching,
    alignment_objective, alignment_distance, identity_action,
    git_rebasin_am, git_rebasin_wm, sign_rebasin_am, sign_rebasin_wm,
)
