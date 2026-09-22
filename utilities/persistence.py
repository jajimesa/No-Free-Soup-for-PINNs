import contextlib
import csv
import glob
import io
import json
from abc import ABC, abstractmethod
from collections import namedtuple
import os

import libraries.deepxde as dde
from libraries.deepxde.backend import torch
import numpy as np
from datetime import datetime, timezone
from .callbacks import ResidualAdaptiveResampling
from .plot import Plotter
import matplotlib.pyplot as plt
from configuration import file_names as fnames
from configuration import regimes
from configuration.architectures import PROBLEM_KEYS, PROBLEMS, ARCHITECTURES
from configuration.hyperparameters import FLOAT64
from configuration.determinism import (
    N_CHILDREN, TRAINING_REGIME_SEED_OFFSET, SEED_BASE, SEED_STRIDE,
)

# Canonical ordering for the .csv
_PROBLEM_ORDER = tuple(PROBLEMS)
_ARCH_ORDER = tuple(ARCHITECTURES)

# Duck-typed stand-in for deepxde's LossHistory, to reconstruct from disk
LossHistory = namedtuple("LossHistory", ["steps", "loss_train", "loss_test"])


def _rank(value, order: tuple) -> tuple:
    """
    Canonical position of `value` in `order`, for sorting CSV rows by a
    column whose natural order isn't alphabetical. Values absent from `order` 
    sort after every known one, alphabetically among themselves, instead of raising.
    """
    try:
        return (0, order.index(value))
    except ValueError:
        return (1, value)


def find_checkpoint(ckpt_path: str, prefer: str = None) -> str:
    """
    Resolves a checkpoint argument to a single .pt file.

    Args:
        ckpt_path: A .pt file path, or a directory containing them.
        prefer: Phase to select when a directory holds several kept bests,
            i.e. "adam" or "lbfgs" -> picks `best_<prefer>.pt`. Ignored
            when `ckpt_path` is a file or no such file exists.

    Returns:
        A file path as-is; else `best_<prefer>.pt`, `best.pt`, the only
        ".pt", the highest-epoch, or the newest one, in that order.

    Raises:
        ValueError: a directory with phase-tagged bests but no `prefer`.
        FileNotFoundError: `prefer` missing among present bests, or no ".pt".
    """
    if os.path.isfile(ckpt_path):
        return ckpt_path

    tagged = glob.glob(fnames.best_ckpt_glob(ckpt_path))

    if prefer is not None:
        wanted = fnames.best_ckpt(ckpt_path, prefer)
        if os.path.isfile(wanted):
            return wanted
        if tagged:
            names = ", ".join(sorted(os.path.basename(t) for t in tagged))
            raise FileNotFoundError(
                f"No {os.path.basename(wanted)} in {ckpt_path} (found: {names})."
            )
        # No tagged bests at all: prefer does not apply, resolve as usual.

    best = fnames.best_ckpt(ckpt_path)
    if os.path.isfile(best):
        return best

    if tagged and prefer is None:
        names = ", ".join(sorted(os.path.basename(t) for t in tagged))
        raise ValueError(
            f"{ckpt_path} holds phase-tagged best(s) ({names}); pass "
            f"prefer='adam'|'lbfgs' or an explicit .pt path to disambiguate."
        )

    pt_files = glob.glob(fnames.any_ckpt_glob(ckpt_path))
    if not pt_files:
        raise FileNotFoundError(f"No .pt checkpoint found in {ckpt_path}")
    if len(pt_files) == 1:
        return pt_files[0]

    numbered = [
        p for p in pt_files
        if os.path.splitext(os.path.basename(p))[0].lstrip("-").isdigit()
    ]
    if numbered:
        return max(numbered, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    return max(pt_files, key=os.path.getmtime)


def find_checkpoints(model_paths: list, prefer: str = None) -> list:
    """
    Resolves a list of model paths to their checkpoint files.

    Args:
        model_paths: Model paths to resolve.
        prefer: Phase to select when a path is a directory holding several
            kept bests; forwarded to `find_checkpoint`.

    Returns:
        List of resolved checkpoint file paths, one per model path.
    """
    missing = [p for p in model_paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Missing model path(s): {missing}")
    return [find_checkpoint(p, prefer=prefer) for p in model_paths]


def load_grid(path: str) -> dict:
    """
    Reads a fixed point grid back (see `utilities/evaluation.py`),
    whatever kind it is.

    Args:
        path: Path to the .npz file, e.g. from `fnames.grid_npz`.

    Returns:
        A dict of the arrays (and scalars) stored in it.

    Raises:
        FileNotFoundError: If the grid has not been built yet.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"No grid at {path}; build it with utilities/evaluation.py first."
        )

    with np.load(path) as grid:
        return {
            key: (None if grid[key].ndim > 0 and grid[key].size == 0 else grid[key])
            for key in grid.files
        }


def load_state_dict(ckpt_path: str) -> dict:
    """
    Loads the raw network state dict from a checkpoint file, without
    rebuilding a model around it.

    Args:
        ckpt_path: A single .pt checkpoint file (see `find_checkpoint` to
            resolve a directory first).

    Returns:
        The checkpoint's "model_state_dict".
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    return checkpoint["model_state_dict"]


def load_state_dicts(checkpoints: list) -> list[dict]:
    """
    Loads the raw state dict from each of several checkpoint files.

    Args:
        checkpoints: Checkpoint file paths.

    Returns:
        List of loaded state dicts, one per checkpoint.
    """
    return [load_state_dict(ckpt_path) for ckpt_path in checkpoints]


def save_state_dict(state_dict: dict, path: str) -> None:
    """
    Writes a raw state dict to `path`, wrapped in the same
    {"model_state_dict": ...} schema `load_state_dict` reads back.

    Args:
        state_dict: Weights to persist.
        path: Destination .pt file; parent directories are created if
            missing.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model_state_dict": state_dict}, path)



_RANKING_INT_FIELDS = ("seed", "rank_physics", "rank_l2")
_RANKING_FLOAT_FIELDS = (
    "physics_score", "l_pde", "l_bc", "l_ic",
    "l2_relative_error", "kendall_tau", "kendall_p_value",
)


def load_ranking(training_regime: str, problem: str, arch: str, save_dir: str = fnames.INGREDIENTS_ROOT) -> list[dict]:
    """
    Reads back the seed ranking rows for one (training_regime, problem, arch)
    combination from `outputs/ingredients/ranking.csv`.

    Args:
        training_regime, problem, arch: Combination to read the rows for.
        save_dir: Directory `ranking.csv` lives in.

    Returns:
        One dict per seed, numeric fields cast back from the CSV's raw
        strings (`l_bc`/`l_ic` become None where the problem carries no
        such term). Not sorted.

    Raises:
        ValueError: Rows exist for the combination but not exactly
            N_CHILDREN of them: a regime is either not ranked yet
            (zero rows) or exactly eight ingredients, never a partial set.
    """
    path = fnames.ranking_csv(save_dir)
    if not os.path.isfile(path):
        return []

    with open(path, newline="") as f:
        raw_rows = list(csv.DictReader(f))

    rows = []
    for row in raw_rows:

        # Skipping unselected (TRAINING_REGIME, PROBLEM, ARCH)
        if row["training_regime"] != training_regime or row["problem"] != problem or row["arch"] != arch:
            continue
        cast = {"training_regime": row["training_regime"], "problem": row["problem"], "arch": row["arch"]}

        # Loading (seed, rank_physics, rank_l2)
        for key in _RANKING_INT_FIELDS:
            cast[key] = int(row[key])

        # Loading (l2_relative_error, kendall_tau,"kendall_p_value)
        for key in _RANKING_FLOAT_FIELDS:
            cast[key] = float(row[key]) if row[key] != "" else None
        rows.append(cast)

    if rows and len(rows) != N_CHILDREN:
        offset = TRAINING_REGIME_SEED_OFFSET[training_regime]
        present = {(row["seed"] - offset - SEED_BASE) // SEED_STRIDE for row in rows}
        missing = sorted(set(range(N_CHILDREN)) - present)
        raise ValueError(
            f"({training_regime}, {problem}, {arch}) has {len(rows)}/{N_CHILDREN} ranked seeds; "
            f"missing ingredient indices {missing}."
        )

    return rows


def load_greedy_history(
    training_regime: str, problem: str, arch: str, soup_regime: str, matching_type: str = "",
    save_dir: str = fnames.SOUPS_ROOT,
) -> list[dict]:
    """
    Reads back the greedy sweep rows for one (training_regime, problem,
    arch, soup_regime, matching_type) combination from
    `outputs/soups/greedy_history.csv` (see `GreedyHistoryCSV`).

    Args:
        training_regime, problem, arch, soup_regime: Combination to read
            the rows for.
        matching_type: git_rebasin alignment ("weight" or "activation")
            to further disambiguate rows by, since soup_regime alone mixes
            both alignments' sweeps together; "" (the default) for
            naive/ensemble rows, which carry no alignment.
        save_dir: Directory `greedy_history.csv` lives in.

    Returns:
        One dict per (ranking_criterion, rank) sweep, with `seeds`/`scores`/
        `accepted` parsed back into lists (aligned by position,
        `accepted[i]` says whether `seeds[i]` was kept). Not filtered by
        ranking_criterion/rank.
    """
    path = fnames.greedy_history_csv(save_dir)
    if not os.path.isfile(path):
        return []

    with open(path, newline="") as f:
        raw_rows = list(csv.DictReader(f))

    rows = []
    for row in raw_rows:
        if (
            row["training_regime"] != training_regime or row["problem"] != problem
            or row["arch"] != arch or row["soup_regime"] != soup_regime
            or row["matching_type"] != matching_type
        ):
            continue
        rows.append({
            "training_regime": row["training_regime"],
            "problem": row["problem"],
            "arch": row["arch"],
            "soup_regime": row["soup_regime"],
            "matching_type": row["matching_type"],
            "ranking_criterion": row["ranking_criterion"],
            "k_sweep": int(row["k_sweep"]),
            "seeds": [int(s) for s in row["seeds"].split(", ")],
            "scores": [float(s) for s in row["scores"].split(", ")],
            "accepted": [a == "True" for a in row["accepted"].split(", ")],
            "num_accepted": int(row["num_accepted"]),
        })

    return rows


_INGREDIENTS_INT_FIELDS = ("ingredient", "attempt", "seed")
_INGREDIENTS_FLOAT_FIELDS = ("rho", "lr", "l2_adam", "l2_lbfgs", "ic_violation", "bc_violation")


def load_ingredients(training_regime: str, problem: str, arch: str, save_dir: str = fnames.INGREDIENTS_ROOT) -> list[dict]:
    """
    Reads back the accepted-attempt rows for one (training_regime, problem,
    arch) combination from `outputs/ingredients/ingredients.csv` (see
    `IngredientsCSV`).

    Args:
        training_regime, problem, arch: Combination to read the rows for.
        save_dir: Directory `ingredients.csv` lives in.

    Returns:
        One dict per ingredient, numeric fields cast back from the CSV's
        raw strings (`ic_violation`/`bc_violation` become None where no
        certificate was run, i.e. the early/late children). Not sorted,
        sort by `ingredient` as needed.
    """
    path = fnames.ingredients_csv(save_dir)
    if not os.path.isfile(path):
        return []

    with open(path, newline="") as f:
        raw_rows = list(csv.DictReader(f))

    rows = []
    for row in raw_rows:

        # Skipping unselected (TRAINING_REGIME, PROBLEM, ARCH)
        if row["training_regime"] != training_regime or row["problem"] != problem or row["arch"] != arch:
            continue
        cast = {"training_regime": row["training_regime"], "problem": row["problem"], "arch": row["arch"]}

        for key in _INGREDIENTS_INT_FIELDS:
            cast[key] = int(row[key])

        for key in _INGREDIENTS_FLOAT_FIELDS:
            cast[key] = float(row[key]) if row[key] != "" else None
        rows.append(cast)

    return rows


def resolve_ingredient(
    training_regime: str, problem: str, arch: str, ingredient: int, save_dir: str = fnames.INGREDIENTS_ROOT,
) -> dict:
    """
    Locates one promoted ingredient's checkpoint on disk, from the row
    `ingredients.csv` recorded for it.

    Args:
        training_regime, problem, arch: Combination the ingredient belongs to.
        ingredient: Ingredient index, 0..N_CHILDREN-1.
        save_dir: Directory `ingredients.csv` lives in.

    Returns:
        The `load_ingredients` row plus `ckpt_path`, the accepted attempt's
        best L-BFGS checkpoint.

    Raises:
        KeyError: If the combination has no row for this ingredient.
    """
    for row in load_ingredients(training_regime, problem, arch, save_dir=save_dir):
        if row["ingredient"] != ingredient:
            continue
        attempt_dir = fnames.seed_dir(
            fnames.lr_dir(fnames.ingredients_dir(training_regime, problem, arch), row["lr"]),
            row["seed"],
        )
        return row | {"ckpt_path": fnames.best_lbfgs_ckpt(fnames.ckpt_dir(attempt_dir))}

    raise KeyError(
        f"No ingredient {ingredient} for ({training_regime}, {problem}, {arch}); "
        f"run pipeline/training/ first."
    )


def restore_into(model: dde.Model, ckpt_path: str, verbose: int = 0, restore_optimizer: bool = True) -> None:
    """
    Loads a checkpoint's weights into an already built model. The optimiser
    state is restored only when the checkpoint carries it, so checkpoints
    holding weights alone are accepted too.

    Args:
        model: Compiled model to restore into.
        ckpt_path: A single .pt checkpoint file.
        verbose: If greater than 0, announces the restore.
        restore_optimizer: If False, the checkpoint's optimiser state (if
            any) is ignored and only the network weights are loaded. Set
            False when the checkpoint's optimiser type doesn't match the one
            just compiled (e.g. restoring an Adam checkpoint into a
            freshly-compiled L-BFGS optimiser).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.net.load_state_dict(checkpoint["model_state_dict"])
    if restore_optimizer and "optimizer_state_dict" in checkpoint:
        model.opt.load_state_dict(checkpoint["optimizer_state_dict"])
    if verbose > 0:
        print(f"Restoring model from {ckpt_path} ...\n")


def load_model(
    problem,
    architecture: list,
    activation: str,
    initialiser: str,
    optimiser: str,
    ckpt_path: str,
    lr: float = None,
    seed: int = None,
    train_points: np.ndarray = None,
    restore_optimizer: bool = True,
) -> dde.Model:
    """
    Rebuilds and compiles a model with its weights loaded from disk, as
    well as installing the given collocation set if provided. Used for
    training or debugging.

    Args:
        problem: Cauchy problem to build the data object from.
        architecture: Network layer sizes; must match the checkpoint's
            architecture.
        activation: Network activation function; must match the
            checkpoint's architecture.
        initialiser: Network weight initialiser; must match the
            checkpoint's architecture.
        optimiser: Optimiser matching the checkpoint's training phase
            ("adam" or "L-BFGS"). Restoring also loads the optimiser
            state, which fails otherwise, unless `restore_optimizer`
            is False.
        ckpt_path: A .pt file path, or a directory containing them.
        lr: Learning rate to compile with; uses the optimiser's default
            if None.
        seed: Random seed to set before building the model.
        train_points: Collocation set to install before restoring, as
            saved by `TrainingArtifacts.save_snapshot`. Replaces the freshly
            drawn points wholesale, so a branch child trains on exactly the
            points its parent held at the branch iteration.
        restore_optimizer: If False, only the network weights are
            restored; the checkpoint's optimiser state is ignored. Set
            False when `optimiser` doesn't match the checkpoint's own
            optimiser type (e.g. resuming an Adam checkpoint straight into
            L-BFGS).

    Returns:
        The restored, compiled `dde.Model`.
    """
    if seed is not None:
        dde.config.set_random_seed(seed)

    net = dde.nn.FNN(architecture, activation, initialiser)
    net = problem.apply_constraints(net)
    data = problem.pde_data()
    if train_points is not None:
        # bc_points() is cached, so it must be dropped for the boundary and
        # initial points to be rebuilt from the restored set instead of this
        # seed's own draw.
        data.train_x_bc = None
        data.replace_with_anchors(train_points)
    model = dde.Model(data, net)
    model.compile(optimiser, lr) if lr is not None else model.compile(optimiser)
    restore_into(model, find_checkpoint(ckpt_path), verbose=1, restore_optimizer=restore_optimizer)
    if lr is not None:
        # restore_into's model.opt.load_state_dict(...) replaces param_groups
        # wholesale in PyTorch, silently clobbering the lr just compiled with.
        for group in model.opt.param_groups:
            group["lr"] = lr
    return model


@contextlib.contextmanager
def silence():
    """
    Suppresses stdout for the block inside (e.g. `model.compile`'s noisy
    printout, especially annoying when called repeatedly).
    """
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def build_net(
    architecture: list,
    activation: str,
    initialiser: str,
    state_dict: dict,
) -> dde.nn.FNN:
    """
    Builds a fresh, bare network and loads a state dict into it.
    
    Args:
        architecture: Network layer sizes; must match the state dict.
        activation: Network activation function; must match the state dict.
        initialiser: Network weight initialiser (irrelevant once the state
            dict is loaded, but required to construct the net).
        state_dict: Weights to load into the network.

    Returns:
        A bare `dde.nn.FNN` with the given weights.
    """
    with silence():
        dde.config.set_default_float("float64" if FLOAT64 else "float32")
    net = dde.nn.FNN(architecture, activation, initialiser)
    net.load_state_dict(state_dict)
    return net


def build_model(
    problem,
    architecture: list,
    activation: str,
    initialiser: str,
    state_dict: dict,
    compiled: bool = False,
) -> dde.Model:
    """
    Builds a fresh model with the given architecture and loads a state dict
    into it, attaching any hard-constraint output transform so predictions
    honour the IC/BC. No optimiser state involved, only used for post-hoc
    scoring/averaging, where only the weights matter.

    Args:
        problem: Cauchy problem to build the data object from.
        architecture: Network layer sizes; must match the state dict.
        activation: Network activation function; must match the state dict.
        initialiser: Network weight initialiser (irrelevant once the state
            dict is loaded, but required to construct the net).
        state_dict: Weights to load into the network.
        compiled: If True, compiles the model with "adam" (lr=1e-3) so it's
            immediately ready for `.predict`. If False (default), the model
            is returned uncompiled.

    Returns:
        A `dde.Model` with the given weights, compiled iff `compiled`.
    """
    net = build_net(architecture, activation, initialiser, state_dict)
    net = problem.apply_constraints(net)
    with silence():
        data = problem.pde_data()
        model = dde.Model(data, net)
        if compiled:
            model.compile("adam", lr=1e-3)  # only needed so model.predict works
    return model


class Persistence(ABC):
    """
    Abstract base for persistence in disk.
    """

    def __init__(self, save_dir: str):
        self.save_dir = save_dir


    @abstractmethod
    def save_all(self, *args, **kwargs) -> None:
        """
        Runs the standard set of save steps for this persistence kind.
        """


    def is_done(self):
        """
        Returns True when `model_dir` holds a completion marker.
        """

        done_path = fnames.done_marker(self.save_dir)
        return os.path.isfile(done_path)


    def write_done_marker(self):
        """
        Writes the completion marker into `model_dir` as the last step, after
        every artifact is persisted, stamping it with the UTC time of writing.
        Usage recommended iif the object of persistence is costly to compute:
        future changes in the computation pipeline would require to delete the
        done markers.
        """
        os.makedirs(self.save_dir, exist_ok=True)
        done_path = fnames.done_marker(self.save_dir)
        with open(done_path, "w") as f:
            f.write(datetime.now(timezone.utc).isoformat() + "\n")


class TrainingArtifacts(Persistence):
    """
    Persistence in disk of everything related to the training process.
    """

    def save_loss_history(self, losshistory_adam, losshistory_lbfgs):
        """
        Saves the Adam and L-BFGS loss histories as a single .npz (train
        loss only, for backward-compatible plotting/tooling), plus
        `trace.npz` (train and test, one entry per test evaluation. See
        `fnames.trace_npz`), the dde .dat and the loss plot for the L-BFGS
        phase. `losshistory_lbfgs` is None when L-BFGS never ran (Adam
        itself stopped on a non-finite loss, or the phase doesn't apply,
        e.g. the parent). Its arrays are then saved empty and the .dat/
        plot are skipped.

        Args:
            losshistory_adam: Loss history returned by the Adam phase.
            losshistory_lbfgs: Loss history returned by the L-BFGS phase,
                or None.
        """
        os.makedirs(self.save_dir, exist_ok=True)
        steps_lbfgs = losshistory_lbfgs.steps if losshistory_lbfgs is not None else []
        loss_train_lbfgs = losshistory_lbfgs.loss_train if losshistory_lbfgs is not None else []
        loss_test_lbfgs = losshistory_lbfgs.loss_test if losshistory_lbfgs is not None else []

        np.savez(
            fnames.loss_history_npz(self.save_dir),
            steps_adam=losshistory_adam.steps, loss_adam=losshistory_adam.loss_train,
            steps_lbfgs=steps_lbfgs, loss_lbfgs=loss_train_lbfgs,
        )
        np.savez(
            fnames.trace_npz(self.save_dir),
            steps_adam=losshistory_adam.steps,
            loss_train_adam=losshistory_adam.loss_train, loss_test_adam=losshistory_adam.loss_test,
            steps_lbfgs=steps_lbfgs,
            loss_train_lbfgs=loss_train_lbfgs, loss_test_lbfgs=loss_test_lbfgs,
        )
        if losshistory_lbfgs is not None:
            dde.utils.save_loss_history(losshistory_lbfgs, fnames.loss_dat(self.save_dir))
            dde.utils.plot_loss_history(losshistory_lbfgs, fname=fnames.loss_history_png(self.save_dir), dpi=300)


    def load_adam_loss_history(self) -> LossHistory:
        """
        Reads the Adam-only loss history back from `trace.npz` (see
        `save_loss_history`), for an attempt resuming straight into L-BFGS
        from a persisted Adam checkpoint. It never gets a live
        losshistory_adam from `model.train()` since Adam didn't run in this
        process.

        Raises:
            FileNotFoundError: If `trace.npz` has not been written yet.
        """
        path = fnames.trace_npz(self.save_dir)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"No trace.npz in {self.save_dir}.")
        with np.load(path) as npz:
            return LossHistory(npz["steps_adam"], npz["loss_train_adam"], npz["loss_test_adam"])


    def save_solution_plot(self, problem, model, title: str = None):
        """
        Saves a plot of the model's predicted solution against `problem`.

        Args:
            problem: Cauchy problem the model was trained on.
            model: Trained model to plot the prediction of.
            title: Small training_regime/problem/arch tag (see
                `utilities.plot.build_plot_title`); omitted if None.
        """
        os.makedirs(self.save_dir, exist_ok=True)
        Plotter.plot(problem, model, save_path=fnames.solution_plot_png(self.save_dir), title=title)


    def save_train_state(self, train_state):
        """
        Saves the best train/test state as .dat files and a plot.

        Args:
            train_state: dde TrainState holding the best recorded step.
        """
        os.makedirs(self.save_dir, exist_ok=True)
        dde.utils.save_best_state(
            train_state,
            fnames.train_dat(self.save_dir),
            fnames.test_dat(self.save_dir),
        )
        dde.utils.plot_best_state(train_state)
        plt.savefig(fnames.best_state_png(self.save_dir), dpi=300)
        plt.close("all")


    def save_rar_points(self, rar: ResidualAdaptiveResampling):
        """
        Saves the collocation set the run started from plus the points RAR
        added, concatenated in addition order. The saved `rar_points` can
        be reshaped as `rar_points.reshape(-1, n_samples, ndim)` to recover
        each RAR batch.

        Args:
            rar: Callback holding the starting points and the rounds run.
        """
        os.makedirs(self.save_dir, exist_ok=True)
        added = []
        iterations = []
        for iteration, X_new in rar.rounds:
            added.append(X_new)
            iterations.append(iteration)
        ndim = rar.initial_train_points.shape[1]

        np.savez(
            fnames.rar_points_npz(self.save_dir),
            initial_train_points=rar.initial_train_points,
            rar_points=np.concatenate(added, axis=0) if added else np.empty((0, ndim)),
            iterations=np.array(iterations, dtype=int),
            n_samples=rar.n_samples,
        )


    def save_rar_plots(self, geom, rounds, inherited_anchors=None, title: str = None):
        """
        Saves one plot per RAR round, each highlighting that round's batch
        against every point added before it. Visual debugging only.

        Args:
            geom: Domain geometry to draw as background.
            rounds: (iteration, X_new) pairs, as returned by
                `ResidualAdaptiveResampling.rounds`.
            inherited_anchors: Anchors carried over from a parent snapshot,
                drawn as already-added points; None when the run started
                from scratch.
            title: Small training_regime/problem/arch tag (see
                `utilities.plot.build_plot_title`); omitted if None.
        """
        save_dir = fnames.rar_plots_dir(self.save_dir)
        os.makedirs(save_dir, exist_ok=True)

        older = []
        if inherited_anchors is not None and len(inherited_anchors):
            older.append(inherited_anchors)

        for iteration, X_new in rounds:
            Plotter.plot_rar(
                geom=geom,
                X_new=X_new,
                X_old=np.concatenate(older, axis=0) if older else None,
                iter=iteration,
                save_dir=save_dir,
                title=title,
            )
            older.append(X_new)


    def save_adam(self, net_state: dict, opt_state: dict, train_x_all: np.ndarray) -> None:
        """
        Saves the state the Adam phase ended at, i.e., weights, optimiser and
        the exact collocation set (including every RAR-added anchor); so
        L-BFGS can resume from it exactly, whether in the same process or a
        later one restarting after an interruption.

        Args:
            net_state: Network state dict at the end of Adam.
            opt_state: Adam optimiser state dict at the end of Adam.
            train_x_all: The whole collocation set at the end of Adam.
        """
        ckpt_dir = fnames.ckpt_dir(self.save_dir)
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(
            {"model_state_dict": net_state, "optimizer_state_dict": opt_state},
            fnames.adam_ckpt(ckpt_dir),
        )
        np.savez(fnames.train_points_npz(ckpt_dir), train_x_all=train_x_all)


    def load_adam_checkpoint(self):
        """
        Reads the Adam-phase checkpoint back (see `save_adam`): where the
        weights ended up plus the exact collocation set in force there, so
        L-BFGS can resume exactly where an interrupted run left off.

        Returns:
            (ckpt_path, train_x_all).

        Raises:
            FileNotFoundError: If the checkpoint or its points npz is missing.
        """
        ckpt_dir = fnames.ckpt_dir(self.save_dir)
        ckpt_path = fnames.adam_ckpt(ckpt_dir)
        points_path = fnames.train_points_npz(ckpt_dir)
        if not os.path.isfile(ckpt_path) or not os.path.isfile(points_path):
            raise FileNotFoundError(f"No Adam checkpoint in {ckpt_dir}.")
        with np.load(points_path) as npz:
            return ckpt_path, npz["train_x_all"]


    def save_best(
        self, net_state: dict, opt_state: dict, tag: str, best_epoch: int, best_loss: float, monitor: str,
    ) -> None:
        """
        Saves the best weights a phase kept (see
        `utilities.callbacks.BestModelKeeper.best_state`), plus a .json
        recording the epoch and loss they came from. `optimizer_state_dict`
        is omitted when `opt_state` is None, which is how the L-BFGS phase
        is saved: its optimiser state is far larger than Adam's and no
        stage reads it back.

        Args:
            net_state: Kept best network state dict.
            opt_state: Kept best optimiser state dict, or None.
            tag: Phase tag the file is named after, e.g. `fnames.LBFGS_TAG`.
            best_epoch: Epoch the best step was seen at.
            best_loss: Monitored loss at that step.
            monitor: Which loss was monitored, "test" or "train".
        """
        ckpt_dir = fnames.ckpt_dir(self.save_dir)
        os.makedirs(ckpt_dir, exist_ok=True)
        checkpoint = {"model_state_dict": net_state}
        if opt_state is not None:
            checkpoint["optimizer_state_dict"] = opt_state
        torch.save(checkpoint, fnames.best_ckpt(ckpt_dir, tag))
        with open(fnames.best_provenance_json(ckpt_dir, tag), "w") as f:
            json.dump(
                {"best_epoch": best_epoch, "best_loss": best_loss, "monitor": monitor},
                f, indent=2,
            )


    def save_snapshot(self, tag: str, net_state: dict, opt_state: dict, train_x_all, **meta) -> None:
        """
        Saves a branch snapshot: the raw model and optimiser state at a
        branch iteration, plus the exact collocation set in force there, so
        a child resumes the parent's trajectory point for point.

        Args:
            tag: Which branch the snapshot serves, e.g.
                `regimes.TRAINING_REGIME_EARLY`.
            net_state: Network state dict at the branch iteration.
            opt_state: Adam optimiser state dict at the branch iteration.
            train_x_all: The whole collocation set at that iteration.
            meta: Additional scalars to stash in the npz; `n_rar_batches` is
                required, since `load_snapshot` reads it back.
        """
        save_dir = fnames.snapshot_dir(self.save_dir, tag)
        os.makedirs(save_dir, exist_ok=True)
        torch.save(
            {"model_state_dict": net_state, "optimizer_state_dict": opt_state},
            fnames.snapshot_ckpt(save_dir),
        )
        np.savez(fnames.train_points_npz(save_dir), train_x_all=train_x_all, **meta)


    def load_snapshot(self, tag: str):
        """
        Reads a branch snapshot back (see `save_snapshot`).

        Args:
            tag: Which branch to read, e.g. `regimes.TRAINING_REGIME_EARLY`.

        Returns:
            (ckpt_path, train_x_all, n_rar_batches).

        Raises:
            FileNotFoundError: If the snapshot has not been written yet.
        """
        save_dir = fnames.snapshot_dir(self.save_dir, tag)
        ckpt_path = fnames.snapshot_ckpt(save_dir)
        points_path = fnames.train_points_npz(save_dir)
        if not os.path.isfile(ckpt_path) or not os.path.isfile(points_path):
            raise FileNotFoundError(
                f"No '{tag}' branch snapshot in {save_dir}; run pipeline/training/parent.py first."
            )
        with np.load(points_path) as npz:
            return ckpt_path, npz["train_x_all"], int(npz["n_rar_batches"])


    def save_config(self, **config) -> None:
        """
        Writes this run's per-seed configuration as JSON, for later
        analysis/reproducibility (e.g. which LR grid cell this seed's Adam
        phase ran at, and which parent iteration it branched from).

        Args:
            config: Arbitrary JSON-serialisable fields.
        """
        os.makedirs(self.save_dir, exist_ok=True)
        with open(fnames.config_json(self.save_dir), "w") as f:
            json.dump(config, f, indent=2)


    def load_config(self) -> dict:
        """
        Reads back this run's per-seed configuration (see `save_config`).

        Returns:
            The persisted config dict.
        """
        with open(fnames.config_json(self.save_dir)) as f:
            return json.load(f)


    def save_all(
        self,
        losshistory_adam,
        losshistory_lbfgs,
        train_state,
        problem=None,
        model=None,
        rar: ResidualAdaptiveResampling = None,
        title: str = None,
    ):
        """
        Runs the standard set of save steps after a train() run.

        Args:
            losshistory_adam: Loss history returned by the Adam phase.
            losshistory_lbfgs: Loss history returned by the L-BFGS phase.
            train_state: dde TrainState holding the best recorded step.
            problem: Cauchy problem the model was trained on, if a
                solution plot should be saved.
            model: Trained model, if a solution plot should be saved.
            rar: Callback holding the RAR history, if it should be
                persisted.
            title: Small training_regime/problem/arch tag (see
                `utilities.plot.build_plot_title`) forwarded to the
                solution plot; omitted if None.
        """
        self.save_loss_history(losshistory_adam, losshistory_lbfgs)
        if problem is not None and model is not None:
            self.save_solution_plot(problem, model, title=title)
        self.save_train_state(train_state)
        if rar is not None:
            self.save_rar_points(rar)


class PersistenceCSV(Persistence):
    """
    Abstract base for the project-wide CSV report tables.
    """

    FIELDNAMES: list


    @abstractmethod
    def _csv_path(self) -> str:
        """
        Path to this table's CSV file under `self.save_dir`.
        """


    @abstractmethod
    def _combo_fields(self) -> tuple:
        """
        FIELDNAMES columns identifying which existing rows belong to a
        combination, in the same order `_replace_combo`'s `combo` is given.
        """


    @abstractmethod
    def _sort_key(self, row: dict) -> tuple:
        """
        Canonical sort position of `row`, matching the sweep's own order
        (e.g. regime before problem before arch before seed).
        """


    def _read_existing_rows(self) -> list:
        """
        Reads every row already in this table, across every combination.
        """
        path = self._csv_path()
        if not os.path.isfile(path):
            return []
        with open(path, newline="") as f:
            return list(csv.DictReader(f))


    def _replace_combo(self, rows: list, combo: tuple) -> None:
        """
        Replaces any existing rows for `combo` with `rows`, keeping every
        other combination's rows untouched, then rewrites the whole table
        sorted by `_sort_key`.

        Args:
            rows: New rows for this combination, keyed by `FIELDNAMES`.
            combo: Values for `_combo_fields()`, identifying which existing
                rows to drop before appending `rows`.
        """
        fields = self._combo_fields()
        kept = [
            row for row in self._read_existing_rows()
            if tuple(row[f] for f in fields) != combo
        ]
        kept.extend(rows)
        kept.sort(key=self._sort_key)

        os.makedirs(self.save_dir, exist_ok=True)
        path = self._csv_path()
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writeheader()
            for row in kept:
                writer.writerow(row)


class IngredientsCSV(PersistenceCSV):
    """
    Persistence of the single, project-wide ingredient table
    (outputs/ingredients/ingredients.csv): one row per (training_regime,
    problem, arch, ingredient), recording which trained attempt was
    accepted and what training measured on it. Written by
    pipeline/training/, read by ranking, cooking and experiments through
    `load_ingredients` / `resolve_ingredient`.
    """

    FIELDNAMES = [
        "training_regime", "problem", "arch", "ingredient", "attempt",
        "rho", "lr", "seed", "l2_adam", "l2_lbfgs", "ic_violation", "bc_violation",
    ]

    def __init__(self, save_dir: str = fnames.INGREDIENTS_ROOT):
        super().__init__(save_dir)


    def _csv_path(self) -> str:
        return fnames.ingredients_csv(self.save_dir)


    def _combo_fields(self) -> tuple:
        return ("training_regime", "problem", "arch")


    def _sort_key(self, row):
        return (
            _rank(row["training_regime"], regimes.TRAINING_REGIME_ORDER),
            _rank(row["problem"], _PROBLEM_ORDER),
            _rank(row["arch"], _ARCH_ORDER),
            int(row["ingredient"]),
        )


    def save_ingredients(self, rows: list, training_regime: str, problem: str, arch: str) -> None:
        """
        Replaces any existing rows for (training_regime, problem, arch) with
        `rows`, keeping every other combination's rows untouched, then rewrites
        the whole table sorted by the sweep's natural order (training_regime,
        problem, arch, ingredient) so re-running a combination doesn't dump its
        rows at the end of the file.

        Args:
            rows: New rows for this combination, one dict per ingredient,
                keyed by `FIELDNAMES`.
            training_regime, problem, arch: Combination `rows` belongs to.
        """
        self._replace_combo(rows, (training_regime, problem, arch))


    def save_all(self, rows: list, training_regime: str, problem: str, arch: str) -> None:
        self.save_ingredients(rows, training_regime, problem, arch)


class QualityCSV(PersistenceCSV):
    """
    Persistence of the single, project-wide model-quality table
    (outputs/ingredients/quality.csv): one row per (problem, arch), pooling
    every training_regime's ingredients (including exhausted ones) into a
    median/IQR summary of l2_lbfgs. Written by pipeline/training/quality.py.
    """

    FIELDNAMES = ["problem", "arch", "n_ingredients", "n_scored", "l2_median", "l2_q1", "l2_q3"]

    def __init__(self, save_dir: str = fnames.INGREDIENTS_ROOT):
        super().__init__(save_dir)


    def _csv_path(self) -> str:
        return fnames.quality_csv(self.save_dir)


    def _combo_fields(self) -> tuple:
        return ("problem", "arch")


    def _sort_key(self, row):
        return (_rank(row["problem"], _PROBLEM_ORDER), _rank(row["arch"], _ARCH_ORDER))


    def save_quality(self, rows: list, problem: str, arch: str) -> None:
        """
        Replaces any existing row for (problem, arch) with `rows`, keeping
        every other combination's rows untouched, then rewrites the whole
        table sorted by (problem, arch).

        Args:
            rows: New row(s) for this combination, keyed by `FIELDNAMES`.
            problem, arch: Combination `rows` belongs to.
        """
        self._replace_combo(rows, (problem, arch))


    def save_all(self, rows: list, problem: str, arch: str) -> None:
        self.save_quality(rows, problem, arch)


class RankingCSV(PersistenceCSV):
    """
    Persistence of the single, project-wide seed ranking table
    (outputs/ingredients/ranking.csv): one row per (training_regime, problem, arch, seed).
    """

    FIELDNAMES = [
        "training_regime", "problem", "arch", "seed",
        "physics_score", "l_pde", "l_bc", "l_ic",
        "l2_relative_error", "rank_physics", "rank_l2",
        "kendall_tau", "kendall_p_value",
    ]

    def __init__(self, save_dir: str = fnames.INGREDIENTS_ROOT):
        super().__init__(save_dir)


    def _csv_path(self) -> str:
        return fnames.ranking_csv(self.save_dir)


    def _combo_fields(self) -> tuple:
        return ("training_regime", "problem", "arch")


    def _sort_key(self, row):
        return (
            _rank(row["training_regime"], regimes.TRAINING_REGIME_ORDER),
            _rank(row["problem"], _PROBLEM_ORDER),
            _rank(row["arch"], _ARCH_ORDER),
            int(row["seed"]),
        )


    def save_ranking(self, rows: list, training_regime: str, problem: str, arch: str) -> None:
        """
        Replaces any existing rows for (training_regime, problem, arch) with `rows`,
        keeping every other combination's rows untouched, then rewrites the
        whole table sorted by the sweep's natural order (training_regime, problem,
        arch, seed) so re-running a combination doesn't dump its rows at
        the end of the file.

        Args:
            rows: New rows for this combination, one dict per seed, keyed
                by `FIELDNAMES`.
            training_regime, problem, arch: Combination `rows` belongs to.
        """
        self._replace_combo(rows, (training_regime, problem, arch))


    def save_all(self, rows: list, training_regime: str, problem: str, arch: str) -> None:
        self.save_ranking(rows, training_regime, problem, arch)



class GridCache(Persistence):
    """
    Persistence in disk of the fixed point grids the scores are measured on.
    """

    def __init__(self, save_dir: str):
        super().__init__(save_dir)


    def save_grid(
        self, problem, X_pde, X_bc, X_ic, u_ic,
        seed, num_pde, num_bc, num_ic, random,
    ):
        """
        Writes a grid as a self-describing .npz. Absent blocks
        (X_bc, X_ic, u_ic) are passed as None and stored as empty arrays;
        `load_grid` turns them back into None on the way out.

        Args:
            problem: The Cauchy problem the blocks were sampled from.
            X_pde, X_bc, X_ic, u_ic: Blocks as returned by `sample_eval_points`.
            seed: Seed the blocks were sampled under.
            num_pde, num_bc, num_ic: Requested point counts per block.
            random: Sampling distribution the blocks were drawn under.
        """
        os.makedirs(self.save_dir, exist_ok=True)
        ndim = X_pde.shape[1]
        problem_key = PROBLEM_KEYS[type(problem)]
        path = fnames.grid_npz(self.save_dir, problem_key)
        np.savez(
            path,
            X_pde=X_pde,
            X_bc=X_bc if X_bc is not None else np.empty((0, ndim)),
            X_ic=X_ic if X_ic is not None else np.empty((0, ndim)),
            u_ic=u_ic if u_ic is not None else np.empty((0, problem.n_outputs)),
            problem=problem_key,
            seed=seed,
            num_pde=num_pde,
            num_bc=num_bc if num_bc is not None else 0,
            num_ic=num_ic if num_ic is not None else 0,
            random=random,
        )

    def save_all(self, problem, grids):
        """
        Writes every grid for one problem in one call.

        Args:
            problem: The Cauchy problem the grids belong to.
            physics_grids: Maps grid kind to a kwargs dict for
                `save_physics_grid` (X_pde, X_bc, X_ic, u_ic, seed, num_pde,
                num_bc, num_ic, random).
        """
        for kwargs in grids.items():
            self.save_grid(problem, **kwargs)


class AveragingArtifacts(Persistence):
    """
    Persistence in disk of a soup/ensemble's own outputs: the averaged
    weights (.pt) and the solution plot (.png).
    """

    def save_soup(self, model: dde.Model, name: str) -> None:
        """
        Saves a soup's averaged weights under `name` in `save_dir`. Only the
        weights are written: a soup is never trained, so it carries no
        optimiser state.

        Args:
            model: Model holding the averaged weights.
            name: Identifies this soup among others in `save_dir`.
        """
        os.makedirs(self.save_dir, exist_ok=True)
        torch.save(
            {"model_state_dict": model.net.state_dict()},
            fnames.soup_ckpt(self.save_dir, name),
        )


    def save_solution_plot(self, problem, model, name: str, model_label: str, title: str = None) -> None:
        """
        Saves a plot of the model's predicted solution against `problem`.

        Args:
            problem: Cauchy problem the model was evaluated on.
            model: Model (or prediction ensemble) to plot the prediction of.
            name: File name stem the plot is saved under.
            model_label: How to caption the prediction panel, e.g.
                "naive/uniform" (this soup/ensemble's soup_regime/soup_type).
            title: Small training_regime/problem/arch tag (see
                `utilities.plot.build_plot_title`); omitted if None.
        """
        os.makedirs(self.save_dir, exist_ok=True)
        Plotter.plot_solution(problem, model, self.save_dir, name, title=title, model_label=model_label)


    def save_greedy_history(self, name: str, seeds: list, history: list) -> None:
        """
        Saves a greedy soup/ensemble's raw acceptance history as JSON, named
        like its other outputs under `name` (see `save_soup`/`save_solution_plot`).

        Args:
            name: Identifies this soup/ensemble among others in `save_dir`.
            seeds: Candidate pool seeds, in the order offered to the greedy
                walk, aligned with `history`.
            history: Acceptance history as returned by `SoupMaker.greedy_soup`/
                `greedy_ensemble`.
        """
        os.makedirs(self.save_dir, exist_ok=True)
        path = fnames.greedy_history_json(self.save_dir, name)
        with open(path, "w") as f:
            json.dump({
                "seeds": seeds,
                "scores": [entry["score"] for entry in history],
                "accepted": [entry["accepted"] for entry in history],
            }, f, indent=2)


    def save_all(
        self, problem, model, name: str, model_label: str, save_weights: bool = True, title: str = None,
        greedy_history: tuple = None,
    ) -> None:
        """
        Runs the standard set of save steps for a soup or ensemble: the
        solution plot, and the averaged weights when the model has them.

        Args:
            problem: Cauchy problem the model was evaluated on.
            model: Model (or prediction ensemble) to plot the prediction of.
            name: Identifies this soup/ensemble among others in `save_dir`.
            model_label: How to caption the prediction panel, e.g.
                "naive/uniform" (this soup/ensemble's soup_regime/soup_type).
            save_weights: If True (default), the model's weights are saved
                under `name`. Pass False for a prediction ensemble, which
                has no single set of weights to save.
            title: Small training_regime/problem/arch tag (see
                `utilities.plot.build_plot_title`) forwarded to the
                solution plot; omitted if None.
            greedy_history: Optional `(seeds, history)` pair. When given,
                also persists the greedy acceptance history as JSON (see
                `save_greedy_history`). Omitted for uniform soups/ensembles,
                which have no such history.
        """
        if save_weights:
            self.save_soup(model, name)
        self.save_solution_plot(problem, model, name, model_label, title=title)
        if greedy_history is not None:
            seeds, history = greedy_history
            self.save_greedy_history(name, seeds, history)


class GreedyHistoryCSV(PersistenceCSV):
    """
    Persistence of the single, project-wide greedy soup acceptance history
    (outputs/soups/greedy_history.csv): one row per (training_regime, problem,
    arch, soup_regime, ranking_criterion, k_sweep) sweep.
    """

    FIELDNAMES = [
        "training_regime", "soup_regime", "matching_type", "problem", "arch",
        "ranking_criterion", "k_sweep",
        "seeds", "scores", "accepted", "num_accepted",
    ]

    def __init__(self, save_dir: str = fnames.SOUPS_ROOT):
        super().__init__(save_dir)


    def _csv_path(self) -> str:
        return fnames.greedy_history_csv(self.save_dir)


    def _combo_fields(self) -> tuple:
        return ("training_regime", "soup_regime", "matching_type", "problem", "arch")


    def _sort_key(self, row):
        return (
            _rank(row["training_regime"], regimes.TRAINING_REGIME_ORDER),
            _rank(row["soup_regime"], regimes.SOUP_REGIME_ORDER),
            _rank(row["matching_type"], regimes.MATCHING_TYPE_ORDER),
            _rank(row["problem"], _PROBLEM_ORDER),
            _rank(row["arch"], _ARCH_ORDER),
            _rank(row["ranking_criterion"], regimes.RANKING_CRITERION_ORDER),
            int(row["k_sweep"]),
        )


    def save_history(
        self, rows: list, training_regime: str, problem: str, arch: str, soup_regime: str, matching_type: str = "",
    ) -> None:
        """
        Replaces any existing rows for (training_regime, soup_regime,
        matching_type, problem, arch) with `rows`, keeping every other
        combination's rows untouched, then rewrites the whole table sorted
        by the sweep's natural order so re-running a combination doesn't
        dump its rows at the end of the file.

        Args:
            rows: New rows for this combination, one dict per (ranking_criterion,
                rank) sweep, keyed by `FIELDNAMES`.
            training_regime, problem, arch, soup_regime: Combination `rows`
                belongs to.
            matching_type: git_rebasin alignment ("weight" or "activation")
                this combination's rows were aggregated under; left as ""
                (the default) for naive/ensemble rows, which carry no alignment.
        """
        self._replace_combo(rows, (training_regime, soup_regime, matching_type, problem, arch))


    def save_all(
        self, rows: list, training_regime: str, problem: str, arch: str, soup_regime: str, matching_type: str = "",
    ) -> None:
        self.save_history(rows, training_regime, problem, arch, soup_regime, matching_type)


class SoupCSV(PersistenceCSV):
    """
    Persistence of the single, project-wide averaging results table
    (outputs/soups/soups.csv): one row per (training_regime, problem, arch,
    soup_regime, soup_type, ranking_criterion, k_sweep).
    """

    FIELDNAMES = [
        "training_regime", "soup_regime", "soup_type", "matching_type", "problem", "arch",
        "ranking_criterion", "k_sweep", "seeds",
        "physics_score", "l_pde", "l_bc", "l_ic", "l2_relative_error",
    ]

    def __init__(self, save_dir: str = fnames.SOUPS_ROOT):
        super().__init__(save_dir)


    def _csv_path(self) -> str:
        return fnames.soups_csv(self.save_dir)


    def _combo_fields(self) -> tuple:
        return ("training_regime", "soup_regime", "soup_type", "matching_type", "problem", "arch")


    def _sort_key(self, row):
        return (
            _rank(row["training_regime"], regimes.TRAINING_REGIME_ORDER),
            _rank(row["soup_regime"], regimes.SOUP_REGIME_ORDER),
            _rank(row["soup_type"], regimes.SOUP_TYPE_ORDER),
            _rank(row["matching_type"], regimes.MATCHING_TYPE_ORDER),
            _rank(row["problem"], _PROBLEM_ORDER),
            _rank(row["arch"], _ARCH_ORDER),
            _rank(row["ranking_criterion"], regimes.RANKING_CRITERION_ORDER),
            int(row["k_sweep"]),
        )


    def save_results(
        self, rows: list, training_regime: str, problem: str, arch: str, soup_regime: str, soup_type: str,
        matching_type: str = "",
    ) -> None:
        """
        Replaces any existing rows for (training_regime, soup_regime,
        soup_type, matching_type, problem, arch) with `rows`, keeping
        every other combination's rows untouched, then rewrites the whole
        table sorted by the sweep's natural order so re-running a
        combination doesn't dump its rows at the end of the file.

        Args:
            rows: New rows for this combination, one dict per (ranking_criterion,
                rank), keyed by `FIELDNAMES`.
            training_regime, problem, arch, soup_regime, soup_type:
                Combination `rows` belongs to.
            matching_type: git_rebasin alignment ("weight" or "activation")
                this combination's rows were aggregated under; left as ""
                (the default) for naive/ensemble rows, which carry no alignment.
        """
        self._replace_combo(
            rows, (training_regime, soup_regime, soup_type, matching_type, problem, arch),
        )


    def save_all(
        self, rows: list, training_regime: str, problem: str, arch: str, soup_regime: str, soup_type: str,
        matching_type: str = "",
    ) -> None:
        self.save_results(rows, training_regime, problem, arch, soup_regime, soup_type, matching_type)

