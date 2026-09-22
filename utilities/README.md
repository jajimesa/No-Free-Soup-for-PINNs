# `utilities`

Shared runtime code used across every pipeline stage (training, cooking, experiments). None of it is problem- or architecture-specific; that lives in `equations/` and `configuration/`.

| Module | Purpose |
|---|---|
| `entrypoint.py` | Reads a script's `(training_regime, problem, arch)` from environment variables, falling back to file-level defaults; shared validation. |
| `sampling.py` | Collocation and evaluation point sampling: RAR-G point counting for the training callback, and the held-out points the experiments scripts score against. |
| `callbacks.py` | DeepXDE training callbacks: `BestModelKeeper` (reinstates the best finite-loss weights if a phase diverges), `ResidualAdaptiveResampling` (RAR-G), `ModelSnapshot` (parent branch snapshots). |
| `evaluation.py` | The two scoring metrics used everywhere downstream: the physics score and the oracle L2 relative error, both computed on a fixed point grid. |
| `grids.py` | Builds and caches the six fixed evaluation point grids (see the main README's "Evaluation grids"). |
| `persistence.py` | Checkpoint and CSV I/O: `TrainingArtifacts` (per-ingredient checkpoints/curves/plots), `AveragingArtifacts` (soup/ensemble checkpoints), and the `*CSV` classes behind `ingredients.csv`, `ranking.csv`, `quality.csv`, `greedy_history.csv`, `soups.csv`. |
| `plot.py` | Solution and loss-curve plotting shared by training and cooking. |
| `aligner.py` | Git/Sign Re-Basin alignment backed by `rebasin_from_scratch` (this project's own implementation). Not used by `pipeline/`; see "Alignment backends" below. |
| `aligner_pleas.py` | The same two algorithms backed by PLeaS Merging. This is the backend `pipeline/cooking/git_rebasin.py` and `sign_rebasin.py` actually call. |
| `soup_maker.py` | Builds a soup or a prediction ensemble from a set of checkpoints/ingredients, under either recipe (uniform/greedy) and either ranking criterion (score/L2). |

## Alignment backends: `aligner.py` versus `aligner_pleas.py`

Both modules expose the same `GitRebasin`/`SignRebasin` interface (taking and returning torch state dicts), but implement the alignment differently. `aligner.py` wraps `rebasin_from_scratch` (explicit matrices, dense MLPs only, not used by the pipeline in practice: too slow); `aligner_pleas.py` wraps PLeaS Merging (index/sign pairs via `torch.fx` tracing, any traceable architecture) and is what `pipeline/cooking/` runs.

| | `aligner_pleas.py` (PLeaS) | `aligner.py` (`rebasin_from_scratch`) |
|---|---|---|
| permutable groups | `torch.fx` + union-find (`get_permutation_spec`) | known from `layer_sizes`; one hidden layer = one group |
| representation of $Q_\ell$ | pair `(P, s)` of indices and signs | matrix $Q_\ell = S_\ell P_\ell$ |
| action | `index_select` + per-axis broadcast | `Q[l] @ W[l] @ Q[l-1].T` |
| WM parametrisation | incremental: `state_b` accumulates, and `A` $= M_\ell Q_\ell^{\top}$ | absolute: `M_l` rebuilt from the neighbouring $Q$ |
| composition | `(oldP[newP], new_s * old_s[newP])` | unnecessary (there are no increments) |
| current value of the subproblem | `A.diag().sum()` | `lap_value(M, g[l-1])` $=\langle Q_\ell, M_\ell\rangle$ |
| AM cost | $Z_\ell Z'^{\top}_\ell + H_\ell H'^{\top}_\ell$ (pools pre- and post-activation) | $H_\ell H'^{\top}_\ell$ |
| architectures | anything traceable | dense MLP only |

The trade-off: `aligner.py` only works for dense MLPs, so networks with convolutions, residual connections or normalisation layers would need PLeaS's union-find machinery instead. For this project's architectures A-E (all MLPs) either would do; `aligner_pleas.py` is the one wired into the pipeline. See [`rebasin_from_scratch/README.md`](../rebasin_from_scratch/README.md) for the algorithm itself (conventions, code-to-formalism map, usage, tests).
