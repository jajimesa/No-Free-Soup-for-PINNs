# Changes applied to PLeaS-Merging from the parent project (PINN Soups)

**Context:** every patch below edits the vendored source directly, the same
way `libraries/deepxde/VENDORED_CHANGES.md` documents direct edits to
DeepXDE. Patches 1 and 2 used to be applied at runtime instead (monkeypatching
from `utilities/pleas_aligner.py`, the first time that module is imported), to keep
this vendored copy identical to upstream; that indirection bought nothing here
in practice (nothing else in this project imports `pleas` without going
through `pleas_aligner.py` first) and cost real complexity -- patch 2 especially
needed a `sys.modules` workaround for a name-shadowing gotcha in
`methods/__init__.py`, on top of `libraries/pleas/methods/activation_matching.py`
no longer showing the code that actually runs. Both are now direct edits, like
patch 4 always was.

**General motivation:** this project trains FNN networks (DeepXDE) with `tanh`
activation on Windows (conda env "PINN_Soups", `torch==2.5.1+cu121`), whereas
PLeaS-Merging was written and tested against vision models (ReLU/GELU) on a GPU
cluster. Re-basin itself runs on CPU here even when a GPU is present — its core
is a SciPy LAP, which is CPU-bound anyway, and PLeaS assumes a CPU default
device — so `utilities/pleas_aligner.py` wraps its methods in `_align_on_cpu`. The
friction points found so far:

## 1) Element-wise activations not recognised by the permutation tracer

**File:** `core/compiler.py`, `PermutationProp.handle_elementwise`

The `PermutationSpec` compiler (`get_permutation_spec`) only shipped factory
handlers for a handful of element-wise functions: `torch.sigmoid`, `F.gelu`,
`F.relu`, `torch.sqrt`. The activations used by DeepXDE (`tanh`, `sin`, `elu`,
`selu`, `sigmoid`, `silu` — see `deepxde/backend/pytorch/tensor.py`) were not
registered, so tracing an FNN with `tanh` activation failed with
`NotImplementedError: No handler for function <built-in method tanh...>`.

**Patch:** `torch.tanh`, `torch.sin`, `F.elu`, `F.selu`, `F.sigmoid`, `F.silu`
added to `handle_elementwise`'s `@register_function_handler(...)` list, next to
`torch.sigmoid` (they are all purely element-wise functions; the handler only
links each input axis to the corresponding output axis, it does not care which
function it is).

**Affects:** `get_permutation_spec` (used by both `GitRebasin.align_WM` and
`GitRebasin.align_AM`).

## 2) Hardcoded `.cuda()` in activation matching

**File:** `methods/activation_matching.py`, `compute_matching_costs`

`compute_matching_costs` moved every dataloader batch to GPU unconditionally:
`x = x.cuda()`. On a machine without CUDA this crashes with a `RuntimeError`
(no GPU to initialise); on a machine *with* CUDA it is just as broken here,
because the networks are deliberately built on CPU, so the batch and the weights
end up on different devices. Nothing else in the file uses CUDA
(`build_cross_module` and `activation_matching` itself are device-agnostic).

**Patch:** `x = x.cuda()` replaced with `x = x.to(device)`, `device` inferred
from the model itself (`next(gm_cross.parameters()).device`, computed once
before the batch loop). Still works the same if this is ever run on a machine
with a GPU.

**Affects:** `GitRebasin.align_AM`.

## 3) (Reference, not a PLeaS patch) `torch.load` without `map_location`

The checkpoints in this project (`checkpoints/burgers/A2/...`) were trained on a
CUDA machine; loading them with a plain `torch.load()` in a CPU-only environment
fails with `"Attempting to deserialize object on a CUDA device..."`. This is not
a PLeaS-Merging bug (`load_state_dict`, in `utilities/persistence.py`, already
uses `map_location=("cuda" if torch.cuda.is_available() else "cpu")`), but it is
noted here alongside the other "Windows/CPU-only" patches to keep all the context
in one place.

## 4) Absolute self-imports rewritten to relative imports

**Files:** `core/__init__.py`, `methods/__init__.py`,
`methods/activation_matching.py`, `methods/partial_matching.py`,
`methods/pleas_merging.py`, `methods/weight_matching.py`

Upstream PLeaS-Merging imports its own submodules absolutely, e.g.
`from pleas.core.utils import Axis`. That only works if `pleas` is importable
as a top-level package — the reason the original vendoring installed it via
`pip install -e` (a plain path-based `import libraries.pleas...` can't satisfy
an internal `from pleas...` import, and PLeaS-Merging's upstream repo name has
a hyphen, `PLeaS-Merging`, which isn't even a valid identifier for a bare
top-level import).

**Patch:** every internal `from pleas.X import Y` / `from pleas.X.Y import Z`
was rewritten to the equivalent relative import (`from .X import Y` /
`from ..X.Y import Z`). This is the same treatment `deepxde` already got
implicitly by virtue of using relative-safe absolute-within-package imports —
`pleas` just needed its self-imports converted to match. With this patch,
`pleas` behaves like an ordinary subpackage: it lives at `libraries/pleas/`
(flattened — the upstream `PLeaS-Merging/pleas/` wrapper folder and its
`experiments/`, `scripts/`, `notebooks/`, `setup.py` were dropped, since they
aren't part of the importable library and this project doesn't run them) and
is imported as `libraries.pleas`, exactly parallel to `libraries.deepxde`. No
`pip install`, no `sys.path` manipulation, no editable-install finder for
Pylance to trip over.

**Affects:** every import of `pleas` in this project. Anywhere upstream
PLeaS-Merging docs or example scripts (in the original, non-vendored repo)
say `import pleas` / `from pleas.X import Y`, read that as
`import libraries.pleas` / `from libraries.pleas.X import Y` here.

## 5) `tqdm` progress bars silenced

**File:** `methods/activation_matching.py`, `compute_matching_costs` and
`activation_matching`

`compute_matching_costs` wraps its batch loop in `tqdm.trange(num_batches)`,
and `activation_matching` wraps its per-axis LSA solve in
`tqdm.tqdm(costs.items())`. Upstream this is reasonable (vision models, large
batch counts); here `align_AM` runs `num_batches=BATCH_SIZE_ACTIVATION`-many
tiny batches and a handful of axes, several times per `git_rebasin.py` run
(once per seed aligned, per ranking criterion, per soup method), so the bars
flash by almost instantly and just spam stray `N/M [00:00<00:00, ...it/s]`
lines into the pipeline's console output.

**Patch:** both calls pass `disable=True` explicitly.

**Affects:** `GitRebasin.align_AM`, and anything downstream that greps/parses
this project's console output (e.g. `pipeline/averaging/run_averaging.sh`).

## How to undo

Every patch is a direct source edit; undoing one means reverting the affected
file(s) to their upstream form. Patch 1 becomes unnecessary if only
factory-supported activations are used (pure relu/gelu/sigmoid, without
tanh/sin/elu/selu/silu); patch 2, if the alignment is ever moved onto the GPU
(i.e. `_align_on_cpu`, in `utilities/pleas_aligner.py`, is dropped too) on a machine
that has one. Undoing patch 4 means reverting every file listed above to its
upstream absolute-import form, and only then would this vendored copy need
pip's editable install (or a `sys.path` shim) again for `pleas` to resolve at
all. Patch 5 can be dropped (or made conditional) if progress feedback during
alignment becomes desirable again.
