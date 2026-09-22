import os
import sys
import traceback

# DeepXDE reads its backend from this env var at import time; must be set first.
os.environ.setdefault("DDE_BACKEND", "pytorch")

results = []  # (name, status), status in {"ok", "warn", "fail"}


def check(name, warn=False):
    def wrapper(fn):
        print(f"[ .. ] {name}")
        try:
            detail = fn()
        except Exception as exc:
            status = "warn" if warn else "fail"
            results.append((name, status))
            print(f"[{'WARN' if warn else 'FAIL'}] {name}: {type(exc).__name__}: {exc}")
            if not warn:
                traceback.print_exc()
            return
        results.append((name, "ok"))
        print(f"[ OK ] {name}{f' -> {detail}' if detail else ''}")

    return wrapper


# --- Python -----------------------------------------------------------------
@check("Python version")
def _():
    v = sys.version_info
    if v < (3, 11):
        raise RuntimeError(f"expected Python >= 3.11, got {v.major}.{v.minor}")
    return f"{v.major}.{v.minor}.{v.micro}"


# --- Core scientific stack --------------------------------------------------
@check("numpy (< 2)")
def _():
    import numpy as np

    if int(np.__version__.split(".")[0]) >= 2:
        raise RuntimeError(f"numpy {np.__version__} >= 2.0 (pin below 2.0)")
    return np.__version__


@check("pandas")
def _():
    import pandas  # analysis/plot_figures.py

    return pandas.__version__


@check("scipy")
def _():
    import scipy

    return scipy.__version__


@check("scikit-learn")
def _():
    import sklearn

    return sklearn.__version__


@check("scikit-optimize (skopt)")
def _():
    import skopt  # required transitively by deepxde.geometry.sampler

    return skopt.__version__


@check("matplotlib")
def _():
    import matplotlib

    matplotlib.use("Agg")  # headless
    return matplotlib.__version__


@check("tqdm")
def _():
    import tqdm

    return tqdm.__version__


# --- PyTorch + CUDA ---------------------------------------------------------
@check("torch import")
def _():
    import torch

    return torch.__version__


@check("CUDA available", warn=True)
def _():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False (CPU-only build?)")
    x = torch.randn(256, 256, device="cuda")  # prove the runtime actually works
    _ = (x @ x).sum().item()
    return f"{torch.cuda.get_device_name(0)} | CUDA {torch.version.cuda}"


@check("torchvision")
def _():
    import torchvision  # used by pleas.core.compiler (torchvision.ops)

    return torchvision.__version__


@check("torchmetrics (pulls torchaudio)")
def _():
    # importing torchmetrics transitively imports torchaudio; a torch/torchaudio
    # build mismatch breaks this whole chain.
    import torchmetrics

    return torchmetrics.__version__


@check("gurobipy import")
def _():
    import gurobipy  # import works without a license; solving large models needs one

    return gurobipy.__version__ if hasattr(gurobipy, "__version__") else "imported"


# --- DeepXDE (pytorch backend) ---------------------------------------------
@check("deepxde import + backend")
def _():
    import libraries.deepxde as dde
    from libraries.deepxde.backend import backend_name

    if backend_name != "pytorch":
        raise RuntimeError(f"backend is '{backend_name}', expected 'pytorch'")
    return f"{dde.__version__} | backend={backend_name}"


# --- PLeaS (vendored) -------------------------------------------------------
@check("libraries.pleas.core import")
def _():
    from libraries.pleas.core.compiler import get_permutation_spec  # noqa: F401
    from libraries.pleas.core.solvers import scipy_solve_lsa  # noqa: F401
    from libraries.pleas.core.utils import Axis, make_identity_perm  # noqa: F401

    return "core.compiler / solvers / utils"


@check("libraries.pleas.methods import (import-trap path)")
def _():
    # importing any pleas.methods.* runs pleas/methods/__init__.py, which eagerly
    # imports pleas_merging -> torchmetrics -> torchaudio.
    from libraries.pleas.methods.weight_matching import weight_matching  # noqa: F401
    from libraries.pleas.methods.activation_matching import activation_matching  # noqa: F401

    return "weight_matching / activation_matching"


# --- Project code (this repo) ----------------------------------------------
@check("project imports (hyperparameters / problems)")
def _():
    from configuration.architectures import ARCHITECTURES, PROBLEMS

    if "burgers_hc" not in PROBLEMS or "A1" not in ARCHITECTURES:
        raise RuntimeError("hyperparameters registries look incomplete")
    return f"{len(PROBLEMS)} problems, {len(ARCHITECTURES)} architectures"


@check("project: sample_eval_points on Burgers geometry")
def _():
    from configuration.architectures import PROBLEMS
    from utilities.sampling import sample_eval_points

    problem = PROBLEMS["burgers_hc"](
        num_domain=200, num_boundary=0, num_test=100, num_initial=0
    )
    X = sample_eval_points(problem, num_pde=128)[0]
    if getattr(X, "shape", (0,))[0] == 0:
        raise RuntimeError("sample_eval_points returned no points")
    return f"sampled {X.shape[0]} domain points, dim {X.shape[1]}"


@check("project: build + train a BurgersHC PINN (2 iters)")
def _():
    import libraries.deepxde as dde
    from configuration.architectures import ARCHITECTURES, PROBLEMS
    from configuration.hyperparameters import ACTIVATION, INITIALISER, LR_BASE
    from utilities.persistence import silence

    # BurgersHC needs no reference .npz and no IC/BC points to build or train.
    problem = PROBLEMS["burgers_hc"](
        num_domain=256, num_boundary=0, num_test=128, num_initial=0
    )
    net = problem.apply_constraints(dde.nn.FNN(ARCHITECTURES["A1"], ACTIVATION, INITIALISER))

    with silence():  # swallow DeepXDE's noisy compile/train printout
        model = dde.Model(problem.pde_data(), net)
        model.compile("adam", lr=LR_BASE)
        losshistory, _ = model.train(iterations=2, display_every=1)

    loss = float(losshistory.loss_train[-1][0])
    if loss != loss:  # NaN guard
        raise RuntimeError("training produced NaN loss")
    device = next(net.parameters()).device.type
    return f"trained 2 iters on {device}, last PDE loss {loss:.3e}"


@check("project: build + train a SchrodingerNLHC PINN (2 iters)")
def _():
    import numpy as np
    import libraries.deepxde as dde
    from configuration.architectures import ARCHITECTURES, PROBLEMS
    from configuration.hyperparameters import ACTIVATION, INITIALISER, LR_BASE
    from utilities.persistence import silence

    # SchrodingerNLHC needs no reference .mat and no IC/BC points to build or
    # train; its Fourier feature transform makes the net input dim 3 (arch C1).
    problem = PROBLEMS["schrodinger_hc"](
        num_domain=256, num_boundary=0, num_test=128, num_initial=0
    )
    net = problem.apply_constraints(dde.nn.FNN(ARCHITECTURES["C1"], ACTIVATION, INITIALISER))

    with silence():  # swallow DeepXDE's noisy compile/train printout
        model = dde.Model(problem.pde_data(), net)
        model.compile("adam", lr=LR_BASE)
        losshistory, _ = model.train(iterations=2, display_every=1)

    loss = float(losshistory.loss_train[-1][0])
    if loss != loss:  # NaN guard
        raise RuntimeError("training produced NaN loss")

    # Hard IC (h=2·sech(x), v=0 at t=0) and periodicity (x=-5 == x=5) hold by
    # construction, independent of the (barely trained) weights.
    pred = model.predict(np.array([[0.0, 0.0], [-5.0, 0.3], [5.0, 0.3]]))
    if not (abs(pred[0, 0] - 2.0) < 1e-5 and abs(pred[0, 1]) < 1e-6):
        raise RuntimeError("hard IC violated at t=0")
    if not np.allclose(pred[1], pred[2], atol=1e-5):
        raise RuntimeError("periodic BC violated (x=-5 vs x=5)")

    device = next(net.parameters()).device.type
    return f"trained 2 iters on {device}, hard IC+BC ok, last PDE loss {loss:.3e}"


# --- Summary ----------------------------------------------------------------
def main():
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    n_ok = sum(1 for _, s in results if s == "ok")
    n_warn = sum(1 for _, s in results if s == "warn")
    n_fail = sum(1 for _, s in results if s == "fail")
    marks = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}
    for name, status in results:
        print(f"  [{marks[status]}] {name}")
    print("-" * 60)
    print(f"  {n_ok} ok, {n_warn} warn, {n_fail} fail")
    print("=" * 60)

    if n_fail:
        print("\nEnvironment is NOT ready: fix the FAIL items above.")
        return 1
    if n_warn:
        print("\nEnvironment works, but check the WARN items (e.g. no CUDA GPU).")
        return 0
    print("\nEnvironment looks good.")
    return 0


if __name__ == "__main__":
    sys.exit(main())