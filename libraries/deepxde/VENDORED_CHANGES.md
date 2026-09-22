# Vendored changes to DeepXDE from the parent project (PINN Soups)

**Context:** this copy of DeepXDE is vendored inside PINN Soups. Unlike the
PLeaS-Merging runtime patches (which are applied via monkeypatching from the
parent project and documented in `PLeaS-Merging/VENDORED_CHANGES.md`), the
changes below are edited **directly** into the vendored source. They are
documented here so that anyone inspecting this vendored copy on its own knows it
is not a pristine upstream checkout.

## 1) Silenced the `set_default_tensor_type` deprecation warning

**File:** `backend/pytorch/tensor.py`

To default new tensors to CUDA, DeepXDE calls
`torch.set_default_tensor_type(torch.cuda.FloatTensor)` at import time. That
function is deprecated as of PyTorch 2.1 and emits a `UserWarning` on every
import:

```
UserWarning: torch.set_default_tensor_type() is deprecated as of PyTorch 2.1,
please use torch.set_default_dtype() and torch.set_default_device() as
alternatives.
```

Since DeepXDE still relies on that call and there is no drop-in replacement
that reproduces the exact same behaviour here, the call is kept but the
specific warning is silenced locally with a `warnings.catch_warnings()` block.
This only suppresses that one message; every other warning still propagates.

**Affects:** any script that imports `deepxde` with the PyTorch backend on a
CUDA machine.

**Bugfix (2026-08-06):** the initial `filterwarnings(message=...)` pattern was
`"torch.set_default_tensor_type() is deprecated"`, used unescaped as a regex.
`warnings.filterwarnings` matches `message` with `re.match`, so the literal
`()` in the pattern was interpreted as an empty capture group instead of
literal parentheses — it matched zero characters instead of the two-character
`()` present in the real warning text, so the whole match failed at that point
and the warning kept showing on every import. Fixed by escaping the
parentheses: `r"torch\.set_default_tensor_type\(\) is deprecated"`.

**Follow-up (2026-08-06):** `set_default_tensor_type(torch.cuda.FloatTensor)`
changes the default dtype/device but does not itself create a CUDA context.
Because of that, the first cuBLAS call in the process (in practice, the first
`.backward()` call) finds no current context, lazily creates the primary one,
and emits a second, separate `UserWarning`:

```
UserWarning: Attempting to run cuBLAS, but there was no current CUDA context!
Attempting to set the primary context...
```

First attempt: calling `torch.cuda.init()` right before `set_default_tensor_type`,
to create the context eagerly at import time. This did **not** work — the
warning kept appearing. Reason: a CUDA "current context" is tracked per OS
thread by the driver, and PyTorch's autograd engine runs CUDA backward passes
on its own dedicated worker thread, separate from the thread that imports
`deepxde` and calls `torch.cuda.init()`. That worker thread still has no
context until it first touches cuBLAS itself, which happens on the first
`.backward()` call anywhere in user code — not at import time — so it can't
be fixed by anything done eagerly in this module.

Final fix: since the triggering call can happen anywhere outside this module,
a local `catch_warnings()` block can't scope it. Instead, the message is
filtered persistently for the life of the process with a plain
`warnings.filterwarnings("ignore", message=..., category=UserWarning)` call
(no `torch.cuda.init()`, no `catch_warnings()`).

## 2) LHS sampling: dropped skopt's `maximin` criterion

**File:** `geometry/sampler.py`

When `train_distribution="LHS"`, DeepXDE draws Latin Hypercube samples via
`skopt.sampler.Lhs()`. That constructor defaults to `criterion="maximin",
iterations=1000`: it regenerates a full LHS design 1000 times and keeps the one
maximizing the minimum pairwise distance, an `O(n^2)` search each iteration.
For `n` in the thousands this costs **tens to hundreds of seconds**,
single-threaded on CPU (measured on this project: ~49 s for 5000 points, ~154 s
for 9000 points).

This dominated wall-clock time in three places, all attributable to the same
call and all worse on many-core/low-single-thread server CPUs:

- the initial collocation-point sampling at data construction (perceived as a
  slow `model.compile`),
- every per-child model rebuild in `load_model` (re-samples the domain), and
- every residual-based adaptive resampling (RAR) round, which draws
  `3 * n_samples` throwaway candidates.

The fix passes `criterion=None`, i.e. the **classic** Latin Hypercube design.
Classic LHS is the Latin Hypercube sampling used in the PINN literature (Raissi
et al.) and permitted as an initial distribution by the RAR-G paper; `maximin`
is an skopt add-on, not part of the method. Sampling becomes ~10000x faster with
no methodological change.

**Affects:** any script sampling with `train_distribution="LHS"` (initial
points, rebuilds, and RAR candidate draws).

## How to undo

Restore the original `skopt.sampler.Lhs()` call (no arguments) in
`geometry/sampler.py`, and restore the original body of
`backend/pytorch/tensor.py`:

```python
if torch.cuda.is_available():
    torch.set_default_tensor_type(torch.cuda.FloatTensor)
```

and remove the `import warnings` line added at the top of the module. The
warning will start showing again but behaviour is otherwise unchanged.
