# `rebasin_from_scratch`

Git Re-Basin and Sign Re-Basin implemented from scratch, with the matrices $P$, $S$, $Q = S\,P$ built explicitly and the action written as the literal matrix product $\widetilde{W}_\ell = Q_\ell W_\ell Q_{\ell-1}^{\top}$.

No PLeaS, no `torch.fx`, no union-find, no `index_select`, no incremental reparametrisations.
Dependencies: `numpy` and `scipy.optimize.linear_sum_assignment`.

```
symmetry.py    the group and its action   (~520 lines)
matching.py    the four algorithms        (~480 lines)
tests.py       42 checks                  (~465 lines)
```

## Conventions

| object | storage | matrix |
|---|---|---|
| $\pi$ | `pi[j] = pi(j)`, 0-indexed | $P_{ij}=\delta_{i,\pi(j)}$, that is $Pe_j=e_{\pi(j)}$ |
| $\xi=(\epsilon_1,\dots,\epsilon_d)$ | `eps[i]` | $S=\operatorname{diag}(\epsilon_1,\dots,\epsilon_d)$ |
| $g=(\xi,\pi)\in G_d$ | `SignedPerm(pi, eps)` | $Q=SP$, with $Q_{ij}=\epsilon_i\delta_{i,\pi(j)}$ |
| $\theta$ | `Params(W, b)`, `W[l]` of shape $(d_\ell,d_{\ell-1})$ | — |
| $g\in\Gamma=\prod_\ell G_{d_\ell}$ | list of `L` `SignedPerm` | `q_matrices` gives $[Q_0,\dots,Q_{L+1}]$ |

`W[0] = b[0] = None`: the Python index matches the mathematical index
$\ell=1,\dots,L+1$ **exactly**. There are no offsets to remember.


| in the paper | in the code |
|---|---|
| Def. *Permutation action on parameters*, eq. `eq:perm_action` | `permutation_matrix`, `act` |
| Prop. *Permutation invariance of the output* | `tests.test_invariance` |
| Def. *Sign-flip symmetry for odd activations*, eq. `eq:sign_flip_action` | `sign_matrix` |
| Def. *Signed permutation group*: the set, eq. `eq:perm_action_on_signs` | `SignedPerm`, `permute_signs` |
| — composition law, eq. `eq:signed_perm_composition` | `SignedPerm.compose` |
| — inverse, eq. `eq:signed_perm_inverse` | `SignedPerm.inverse` |
| — action on parameters, eq. `eq:signed_perm_param_action` | `act` (case $L=1$) |
| Def. *Signed permutation matrices*, eq. `eq:signed_action` | `q_matrices`, `act` |
| Prop. *Signed equivariance, invariance, isometry* (iii), eq. `eq:inner_product_objective` | `alignment_objective` |
| $\mathrm{LAP}(A)=\arg\max_\pi\sum_j A_{\pi(j),j}$ | `solve_lap` |
| **Prop. *Exact sign elimination***, eq. `eq:sign_elimination` | **`solve_signed_lap`** |
| Alg. `Signed-AM`, $C_\ell=H_\ell H'^{\top}_\ell$ | `cross_correlation`, `activation_matching(signed=True)` |
| $M_\ell$, eq. `eq:swm_M` | **`matching_matrix`** |
| Alg. `Signed-WM` | `weight_matching(signed=True)` |
| Alg. `Multistart Signed-WM` | `multistart_weight_matching` |
| Lemma *Layerwise-uniform sign flips*, eq. `eq:uniform_flip_action` | `uniform_flip` |
| Prop. *Guarantees of Multistart Signed-WM* | `tests.test_uniform_flips` |
| Prop. *Exact recovery under symmetry-related checkpoints* | `tests.test_recovery` |
| Prop. *Permutation-only matching cannot repair a sign flip* | `tests.test_recovery` |
| Git Re-Basin (unsigned), in both algorithms | `signed=False` |


## Usage

```python
import numpy as np
from rebasin_from_scratch import (
    from_state_dict, to_state_dict, act,
    sign_rebasin_am, sign_rebasin_wm, git_rebasin_am, git_rebasin_wm,
    alignment_distance, forward,
)

theta   = from_state_dict(reference_state_dict)    # keys 'linears.{i}.weight' / '.bias'
theta_p = from_state_dict(candidate_state_dict)
X       = matching_grid                            # (N, d_0), embed_features already applied

# Sign Re-Basin, activation matching (exact per layer, layers decoupled)
g = sign_rebasin_am(theta, theta_p, X)

# Sign Re-Basin, weight matching with multistart
g = sign_rebasin_wm(theta, theta_p, pattern_budget=256)

# Git Re-Basin (permutations only), for comparison
g = git_rebasin_am(theta, theta_p, X)
g = git_rebasin_wm(theta, theta_p)

aligned = act(theta_p, g)
print(alignment_distance(theta, theta_p, g))
new_state_dict = to_state_dict(aligned, like=candidate_state_dict)
```

For the pipeline, `utilities/aligner.py` offers an alternative implementation of the PLeaS-based aligner (`utilities/aligner_pleas.py`) used in practice.

## Tests

```bash
cd rebasin_from_scratch
python tests.py            # 51 checks, ~2 s
python tests.py --table    # + table of recovery rates, ~12 s
```
