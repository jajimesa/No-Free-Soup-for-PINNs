# PINN Soups

## Idea

A PINN encodes a Cauchy problem (a PDE plus boundary and initial conditions) into the loss of a network $u_\theta$. In its original, *soft-constrained* (SC) form the loss is a weighted sum of residuals:

$$
\mathcal{L}(\theta) = \lambda_f \mathcal{L}_f(\theta) + \lambda_b \mathcal{L}_b(\theta) + \lambda_0 \mathcal{L}_0(\theta)
$$

with $\mathcal{L}_f$, $\mathcal{L}_b$, $\mathcal{L}_0$ the mean squared residuals of the PDE, the boundary conditions and the initial condition. The *hard-constrained* (HC) variant instead bakes the boundary/initial data into the network's output via an ansatz:

$$u_\theta(t,x) = G(t,x) + A(t,x) N_\theta(t,x)$$

so the conditions hold for every $\theta$ and the loss collapses to:

$$\mathcal{L} \equiv \mathcal{L}_f$$

Both forms are implemented for every PDE in this project (the `_hc` suffix on a problem key selects the hard-constrained one). Both forms are implemented for every PDE in this project (the `_hc` suffix on a problem key selects the hard-constrained one).

Given a pool of $k$ PINNs sharing an architecture and differing only in their trained weights $\{\theta_i\}_{i=1}^{k}$ (an **ingredient** is one such trained checkpoint), there are two ways to collapse the pool into a single predictor. A **model soup** averages in parameter space:

$$
\bar{\theta} = \sum_{i=1}^{k}\beta_i\,\theta_i, \qquad \sum_{i=1}^{k}\beta_i = 1,\quad \beta_i \geq 0
$$

An **output ensemble** instead averages in function space:

$$
\bar{u}(x) = \sum_{i=1}^{k}\beta_i\,u_{\theta_i}(x), \qquad \sum_{i=1}^{k}\beta_i = 1,\quad \beta_i \geq 0
$$

A soup yields a single network $u_{\bar\theta}$: it keeps the $\mathcal{O}(1)$ query cost and the continuous, differentiable surrogate that is a PINN's whole appeal over mesh-based solvers. An ensemble instead averages predictions at an $\mathcal{O}(k)$ query cost, but for a *linear* PDE it is an exact solution by superposition (if every ingredient solves a linear operator $\mathcal{F}$, so does $\bar u$). That makes the ensemble the natural control: it combines the very same ingredients as a soup, just in the other space, so any gap between the two isolates what weight averaging costs.  Two **recipes** build either kind of average from a ranked pool: the *uniform* recipe takes $\beta_i = 1/k$; the *greedy* recipe sorts ingredients by individual quality and appends the next one only if it improves a held-out metric. Two metrics play that role. The **physics score**,

$$
\mathrm{Score}(\theta) = \mathcal{L}_f(\theta) + \mathcal{L}_b(\theta) + \mathcal{L}_0(\theta)
$$

needs no reference solution (it reduces to $\mathcal{L}_f$ under hard constraints) and is what a practitioner has in practice. The **relative L2 error**,

$$
e_{L^2}(u) = \frac{\lVert u - u^* \rVert_{L^2(\Omega)}}{\lVert u^* \rVert_{L^2(\Omega)}}
$$

needs a reference solution $u^*$ (analytic or precomputed numerically), so it is an *oracle*, used here as an upper bound on how good the physics-score proxy could ever do.

Since independently trained networks are not, in general, safe to average (their weights can sit in different, permutation-equivalent basins), this project also benchmarks *alignment*: transporting one ingredient into another's basin by a symmetry that leaves its function unchanged before averaging. **Git Re-Basin** does so via permutations of hidden units (Weight Matching and Activation Matching); **Sign Re-Basin** is this project's extension to the sign-flip symmetry that odd activations such as `tanh` (the activation used throughout) admit in addition to permutations.

Finally, since a soup and an ensemble are only as good as their ingredients' shared history, **training regimes** control how much training the `k = 8` ingredients of a (problem, architecture) pair have in common: `independent` (separate seeds and initialisations, no shared training at all), `early` (children fork from one shared parent partway through its Adam phase) and `late` (children fork later, closer to convergence). This is the axis the paper uses to probe linear mode connectivity between the ingredients.

## Repository layout

| Path | Contents |
|---|---|
| `configuration/` | Central registries: architectures, PDE-to-architecture mapping, hyperparameters, seeds, regime/token names, output file/path naming. |
| `equations/` | One module per PDE (SC and HC), each a self-contained Cauchy problem (residual, boundary/initial conditions, reference-solution loading) on top of DeepXDE and the cached reference solutions (`equations/solutions/`). |
| `grids/` | Evaluation point grids, cached to disk on first use (see "Evaluation grids" below). Not version-controlled: regenerated deterministically from the problem and a fixed seed. |
| `libraries/` | Vendored third-party dependencies (see below). |
| `rebasin_from_scratch/` | A from-scratch, dependency-light reference implementation of Git/Sign Re-Basin, kept as a cross-check of the alignment code. Not used by the pipeline due to its lower computational speed. |
| `utilities/` | Shared runtime code used across pipeline stages: model building/persistence, sampling and RAR, evaluation metrics, plotting, the two alignment backends (`aligner.py`, PLeaS-backed `aligner_pleas.py`) and the soup/ensemble builder (`soup_maker.py`). See its own [README](utilities/README.md) for a module-by-module breakdown. |
| `pipeline/` | The benchmark itself, in three stages (training, cooking, experiments); see "Pipeline" below. |
| `outputs/` | Generated artifacts: trained ingredients, soups and analysis results. Only the summary CSVs and the LaTeX tables (`outputs/results/tables/*.tex`) are tracked in git; checkpoints and figures are regenerated locally. |
| `requirements.txt` | Pinned Python dependencies. |
| `env_sanity_test.py` | Environment sanity check (see "Installation"). |

## Installation

The ideal project usage is through `conda` environment, Python >= 3.11, PyTorch 2.5.1 with CUDA 12.1.

```bash
conda create -n PINN_Soups python=3.11
conda activate PINN_Soups
pip install -r requirements.txt
```

`requirements.txt` pins PyTorch/torchvision/torchaudio against the CUDA 12.1 wheel index, plus DeepXDE's runtime dependencies (`numpy<2`, `scipy`, `scikit-learn`, `scikit-optimize`), `gurobipy` (used by the PLeaS-backed alignment routines) and the usual `pandas`/`matplotlib`/`tqdm`.

Then verify the environment end to end (imports, CUDA, DeepXDE with the PyTorch backend, the vendored PLeaS package, and a couple of real, tiny training runs on this project's own code):

```bash
python env_sanity_test.py
```

Exit code `0` means every required check passed (a missing CUDA GPU is only a warning, not a failure).

## Vendored libraries

Two third-party libraries are vendored under `libraries/` (imported as `libraries.deepxde` / `libraries.pleas`, no `pip install -e` or `sys.path` tricks needed) rather than pulled from PyPI, so that local patches can be applied directly to the source and documented in place. Each has its own `VENDORED_CHANGES.md` describing exactly what was changed and why (a handful of Windows/CPU/activation-support fixes and a couple of performance patches); nothing here changes their published behaviour beyond that.

- **DeepXDE** (Lu et al., *DeepXDE: A Deep Learning Library for Solving Differential Equations*, SIAM Review, 2021) is the library every PDE in `equations/` and every training script is built on: it supplies the network definitions, collocation sampling, residual-based adaptive resampling and the training loop.
- **PLeaS Merging** (Nasery, Hayase, Koh & Oh, *PLeaS: Merging Models with Permutations and Least Squares*, CVPR, 2025) supplies the Weight Matching and Activation Matching routines originally introduced by Git Re-Basin (Ainsworth, Hayase & Srinivasa, ICLR 2023), which `utilities/aligner_pleas.py` wraps to implement both Git Re-Basin and this project's Sign Re-Basin extension for arbitrary (traceable) architectures.

## PDE suite and architectures

Six Cauchy problems, each available as a soft-constrained (`<name>`) and a hard-constrained (`<name>_hc`) PINN:

| Problem | Linear | Evolutionary | Note |
|---|---|---|---|
| `allen_cahn`   | no  | yes | stiff, cubic reaction term |
| `burgers`      | no  | yes | viscous, sharp shock front |
| `convection`   | yes | yes | pure advection, periodic |
| `heat`         | yes | yes | linear diffusion |
| `helmholtz`    | yes | no  | 2D, stationary, oscillatory |
| `schrodinger`  | no  | yes | complex-valued (dual output), periodic |

The linear/nonlinear split matters for the benchmark: for a linear PDE the output ensemble is an *exact* solution by superposition, so a soup's failure on `convection`, `heat` or `helmholtz` cannot be blamed on the equation itself.

All networks are `tanh` MLPs with Glorot-normal initialisation, 4 hidden layers deep, swept across width. Problems that need it use a dedicated architecture family: a single-output network for most problems (family `A`), a dual-output network for Schrödinger (`B`), and Fourier-feature input embeddings for the periodic hard-constrained problems, which mitigate the spectral bias on their high-frequency modes (`C` to `E`).

| Architecture | Depth | Width |
|---|---|---|
| `narrow`   | 4 | 64  |
| `standard` | 4 | 128 |
| `wide`     | 4 | 256 |

Note that `configuration/architectures.py` also defines a fourth size, `overparametrised` (width 512), but it is **not part of this study**: only a handful of exploratory replicas were ever trained with it (`burgers` alone), training cost at the full budget made it impractical to run across the whole suite, and it was dropped.

Twelve problems (six PDEs, soft- and hard-constrained) times three architecture sizes times three training regimes gives 108 configurations; trained `k = 8` times each, that is 864 ingredients for a complete sweep.

## Training and soup regimes

**Training regimes** (`configuration/regimes.py`, `TRAINING_REGIME_*`) fix how much training the 8 ingredients of a (problem, architecture) pair share, at a fixed total budget of iterations and collocation points:

| Regime | Adam shared | Forks at |
|---|---|---|
| `independent` | 0%  | never (separate seeds and initialisations from scratch) |
| `early`       | 50% | iteration 10,000 of the shared parent's Adam phase |
| `late`        | 75% | iteration 15,000 of the shared parent's Adam phase |

For `early`/`late`, a single **parent** trajectory is trained per (problem, architecture); each **child** resumes from the parent's snapshot at the fork iteration, inherits its collocation/RAR points up to that instant, and then diverges under its own seed and learning rate for the rest of Adam and all of L-BFGS. Ingredient diversity, in every regime, comes from the seed (which collocation/RAR points are drawn, and, for `independent`, the network's own initialisation) and the learning rate, swept as `LR_BASE * RHO_GRID[i]` across the 8 ingredients (`configuration/hyperparameters.py`), from `1e-4` up to the base `1e-3`.

**Soup regimes** (`SOUP_REGIME_*`) are the four averaging methods compared, plus the output-ensemble control:

| Regime | Alignment | Note |
|---|---|---|
| `ensemble`     | none                        | output-space control (the oracle regime: only ranked by L2) |
| `naive`        | none                        | parameter-space baseline, no alignment |
| `git_rebasin`  | Weight Matching / Activation Matching | permutation symmetry |
| `sign_rebasin` | Weight Matching / Activation Matching | permutation + sign symmetry (odd activations) |

Each regime (`ensemble` excepted) is built under two **recipes** (`SOUP_TYPE_*`): `uniform` and `greedy`, and the greedy recipe is run under both **ranking criteria** (`RANKING_CRITERION_*`): `score` (the physics score, the practical proxy) and `l2` (the oracle). Every recipe sweeps the number of ingredients `k = 1..8` and reports where along that sweep it stops helping.

## Pipeline

```
training  →  cooking  →  experiments
```

All scripts run from the repository root with `PYTHONPATH` pointing at it (the `.sh` wrappers already set this up). Every `pipeline/**/*.py` script processes **one** `(training_regime, problem, arch)` combination at a time, parameterised by the `PINN_TRAINING_REGIME` / `PINN_PROBLEM` / `PINN_ARCH` environment variables (falling back to the constants at the top of the file when unset); the `.sh` wrappers sweep many combinations via `--regime`/`--problem`/`--arch`/`--exclude` and accept `PYTHON=...` to pick the interpreter.

### 1. Training (`pipeline/training/`)

Trains the 8 ingredients of each (regime, problem, arch) with Adam (20,000 iterations, five rounds of residual-based adaptive resampling) followed by L-BFGS (up to 15,000 iterations), certifying every attempt (`equations/cauchy_certificate.py`) against its held-out grid and retrying (up to `MAX_ATTEMPTS`) until one is accepted, or keeping the best rejected attempt if every retry fails.

- `independent.py`: the `independent` regime, trained from scratch.
- `parent.py`: the shared trajectory `early`/`late` fork from; saves a snapshot at each branch iteration. Idempotent (an already-accepted parent is detected and skipped).
- `child.py`: resumes one parent snapshot and diverges (`early`/`late`).
- `ingredients.py`: rebuilds the ingredient table from what is already on disk (never retrains).
- `ranking.py` / `quality.py`: see more below in its own subsection.

**Output (`outputs/ingredients/`):**

- `<regime>/<problem>/<arch>/lr_<lr>/seed_<seed>/`: checkpoints (`ckpt/adam.pt`, `ckpt/best_lbfgs.pt` and their provenance `.json`), the certification verdict (`config.json`), loss curves, `solution_plot.png`, train/test point files, RAR points and a `.done` marker.
- `parent/<problem>/<arch>/.../snapshots/<early|late>/`: the parent snapshot each child forks from.
- `ingredients.csv`: one row per ingredient (accepted, or the best rejected attempt if every retry was exhausted).
- `quality.csv`: one row per (problem, arch), aggregating all three training regimes (`n_ingredients`, `n_scored`, and the median/IQR of the L2 error).

```bash
bash pipeline/training/run_training.sh --regime independent --problem burgers --arch narrow,standard,wide
bash pipeline/training/run_training.sh --arch narrow,standard,wide --parent-only        # stage every parent first
bash pipeline/training/run_training.sh --arch narrow,standard,wide --regime early --gpu 0   # then fan out per GPU
bash pipeline/training/run_training.sh --arch narrow,standard,wide --regime late --gpu 1
bash pipeline/training/report_training.sh --arch narrow,standard,wide     # rebuilds ingredients/ranking/quality.csv
bash pipeline/training/training_status.sh --pending                        # read-only progress panel
```

```bash
PYTHONPATH=. PINN_PROBLEM=burgers PINN_ARCH=A2 python pipeline/training/independent.py
PYTHONPATH=. PINN_PROBLEM=burgers PINN_ARCH=A2 python pipeline/training/parent.py
PYTHONPATH=. PINN_TRAINING_REGIME=early PINN_PROBLEM=burgers PINN_ARCH=A2 python pipeline/training/child.py
```

#### 1.2. Ranking and quality (`pipeline/training/`)

`ranking.py` scores every ingredient with the physics score and the L2 error on the `ranking` grid, produces two rankings (by score, by L2) and their Kendall tau (how well the practical proxy agrees with the oracle). `quality.py` aggregates `ingredients.csv` into `quality.csv` (median and interquartile range of the L-BFGS L2 error) per (problem, arch), pooling the three training regimes. Both run as part of `report_training.sh` above.

**Output (`outputs/ingredients/`):** `ranking.csv` (one row per training_regime/problem/arch/seed, with `physics_score`, `l_pde`, `l_bc`, `l_ic`, `l2_relative_error`, `rank_physics`, `rank_l2`, `kendall_tau`, `kendall_p_value`), and `quality.csv` (see stage 1). Both are rendered for the paper in the experiments stage, by `score_fidelity.py` and `generate_quality_table.py` respectively.

### 3. Cooking (`pipeline/cooking/`)

Builds every soup/ensemble regime, under both recipes and both ranking criteria, sweeping `k = 1..8`:

- `naive.py`: direct weight average, no alignment.
- `git_rebasin.py` / `sign_rebasin.py`: align (Weight Matching and Activation Matching) against the best ingredient before averaging; also persists the aligned checkpoints.
- `ensemble.py`: averages *predictions*, not weights; ranked by L2 only (the oracle regime).
- `greedy_history.py`: rebuilds the greedy accept/reject history from the `.json` files already on disk.
- `soups.py`: re-evaluates (physics score + L2) every soup/ensemble already built and consolidates the final table.

**Output (`outputs/soups/`):**

- `regimes/<regime>/<soup_regime>/[<alignment>/]<uniform|greedy>/<problem>/<arch>/`: averaged weights (`soup_<stem>_<type>_<criterion>_k=<k>.pt`), a solution plot, and, for the greedy recipe, the raw acceptance history (`..._k=<k>_history.json`).
- `regimes/<regime>/<git_rebasin|sign_rebasin>/aligned/<alignment>/<problem>/<arch>/`: aligned per-seed checkpoints.
- `greedy_history.csv`: the global greedy acceptance history.
- `soups.csv`: the global results table (physics score, L2 error) per (regime, soup_regime, soup_type, matching_type, problem, arch, criterion, k).

```bash
bash pipeline/cooking/run_cooking.sh --regime independent --problem burgers --arch A2
bash pipeline/cooking/run_cooking.sh --stage naive,git_rebasin       # a subset of the four regimes
bash pipeline/cooking/report_cooking.sh                               # rebuilds greedy_history.csv + soups.csv
bash pipeline/cooking/cooking_status.sh --pending
```

```bash
PYTHONPATH=. PINN_TRAINING_REGIME=independent PINN_PROBLEM=burgers PINN_ARCH=A2 python pipeline/cooking/naive.py
PYTHONPATH=. PINN_TRAINING_REGIME=independent PINN_PROBLEM=burgers PINN_ARCH=A2 python pipeline/cooking/git_rebasin.py
PYTHONPATH=. PINN_TRAINING_REGIME=independent PINN_PROBLEM=burgers PINN_ARCH=A2 python pipeline/cooking/sign_rebasin.py
PYTHONPATH=. PINN_TRAINING_REGIME=independent PINN_PROBLEM=burgers PINN_ARCH=A2 python pipeline/cooking/ensemble.py
```

### 4. Experiments (`pipeline/experiments/`)

Independent analysis scripts, run via `run_experiments.sh`. Each reads the stage tables (`soups.csv`, `ranking.csv`, `quality.csv`, `greedy_history.csv`); the ones noted also evaluate checkpoints directly or reread another script's CSV. Everything is written under `outputs/results/` -- `data/` for the CSV behind every number, `figures/` for the plots, `tables/` for the LaTeX tables the paper `\input`s (`data/*.csv` and `tables/*.tex` are tracked in git, the figures are not).

```bash
bash pipeline/experiments/run_experiments.sh                                      # every script
bash pipeline/experiments/run_experiments.sh --script loss_barrier,greedy_survival_curves
```

## Evaluation grids

Every score in the pipeline is computed on a fixed point grid, sampled once per problem and cached under `./grids/<grid>/<problem>.npz` (regenerated by whichever script needs it first if missing; never tracked in git, since it is fully determined by the problem's geometry and a fixed seed). There are six:

| Grid | Used by | Purpose |
|---|---|---|
| `certification` | training | admits or rejects a replica as it finishes training |
| `ranking`       | ranking  | ranks ingredients under the physics score and the L2 error |
| `greedy`        | cooking  | scores each greedy accept/reject decision |
| `tasting`       | cooking, experiments | scores the finished soups and ensembles, and the loss-barrier curves, on points held out from every grid above |
| `activation`    | cooking  | feeds Activation Matching in Git/Sign Re-Basin |
| `ref`           | ranking, cooking | the reference solution's own points, for the L2 error (the solution values themselves are cached per problem, in `equations/`, not here) |

## Running a full benchmark

In the order that avoids redundant work (parents trained once, ahead of the children that share them):

```bash
conda activate PINN_Soups
python env_sanity_test.py

# 1. Training: independent regime has no shared parent, so it can run any time.
bash pipeline/training/run_training.sh --arch narrow,standard,wide --regime independent

# 2. Stage every parent once, then fan the children out (optionally one GPU each).
bash pipeline/training/run_training.sh --arch narrow,standard,wide --parent-only
bash pipeline/training/run_training.sh --arch narrow,standard,wide --regime early --gpu 0
bash pipeline/training/run_training.sh --arch narrow,standard,wide --regime late  --gpu 1

# 3. Ranking & quality tables (rebuilt from what training already certified on disk).
bash pipeline/training/report_training.sh --arch narrow,standard,wide

# 4. Cooking: every soup/ensemble regime, both recipes, both ranking criteria, k = 1..8.
bash pipeline/cooking/run_cooking.sh --arch narrow,standard,wide
bash pipeline/cooking/report_cooking.sh --arch narrow,standard,wide

# 5. Analysis: final tables and figures under outputs/results/.
bash pipeline/experiments/run_experiments.sh
```

`--problem`/`--exclude` narrow any of the sweep commands above to a subset of the twelve problems; `training_status.sh --pending` and `cooking_status.sh --pending` are safe, read-only ways to check what is left before moving to the next stage.
