import os
os.environ["DDE_BACKEND"] = "pytorch"

import torch
import libraries.deepxde as dde
import matplotlib
matplotlib.use("Agg")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[PARENT] Using device: {DEVICE}")

from equations.cauchy_problem import CauchyProblemHC
from equations.cauchy_certificate import CERTIFICATES
from utilities.evaluation import l2_relative_error
from utilities.grids import build_grid
from utilities.persistence import (
    build_model, load_grid, load_model, load_state_dict, GridCache, TrainingArtifacts,
)
from utilities.plot import build_plot_title
from utilities.sampling import count_collocation_points
from utilities.callbacks import BestModelKeeper, ModelSnapshot, ResidualAdaptiveResampling
from utilities.entrypoint import env_str, env_bool, validate_run_params
from configuration.architectures import ARCHITECTURES, PROBLEMS
from configuration.hyperparameters import (
    ACTIVATION, INITIALISER, LR_BASE,
    NUM_PDE_TRAINING, NUM_BC_TRAINING, NUM_IC_TRAINING, NUM_TEST, SAMPLING_DISTRIBUTION,
    RAR_PERIOD, RAR_SAMPLES, RAR_PLOT,
    ADAM_ITERATIONS, LBFGS_ITERATIONS,
    EARLY_BRANCH_ITERATION, LATE_BRANCH_ITERATION,
)
from configuration.determinism import MAX_ATTEMPTS, parent_seed
from configuration import file_names as fnames
from configuration import regimes


######################################################################
PROBLEM = "burgers"
ARCH    = "A2"

FLOAT64 = True
######################################################################

PROBLEM = env_str("PINN_PROBLEM", PROBLEM)
ARCH    = env_str("PINN_ARCH", ARCH)
FLOAT64 = env_bool("PINN_FLOAT64", FLOAT64)

# The parent explores at the top of the learning-rate grid; each child resumes at
# its own RHO_GRID value.
PARENT_LR  = LR_BASE
RAR_ROUNDS = ADAM_ITERATIONS // RAR_PERIOD

if FLOAT64:
    print("[PARENT] Using float64 precision.")
    dde.config.set_default_float("float64")

validate_run_params(PROBLEM, ARCH)

# Checking if every hyperparameter makes sense...
if not 0 < EARLY_BRANCH_ITERATION < LATE_BRANCH_ITERATION < ADAM_ITERATIONS:
    raise ValueError(
        f"EARLY_BRANCH_ITERATION ({EARLY_BRANCH_ITERATION}) and LATE_BRANCH_ITERATION "
        f"({LATE_BRANCH_ITERATION}) must satisfy 0 < early < late < ADAM_ITERATIONS "
        f"({ADAM_ITERATIONS})."
    )


# Setting up the problem (equation + architecture)...
is_hc = issubclass(PROBLEMS[PROBLEM], CauchyProblemHC)
num_boundary = 0 if is_hc else NUM_BC_TRAINING
num_initial  = 0 if is_hc else NUM_IC_TRAINING

architecture = ARCHITECTURES[ARCH]
path = fnames.parent_ingredients_dir(PROBLEM, ARCH)
os.makedirs(path, exist_ok=True)
title = build_plot_title(fnames.PARENT_DIR_NAME, PROBLEM, ARCH)

problem = PROBLEMS[PROBLEM](
    num_domain=NUM_PDE_TRAINING,
    num_boundary=num_boundary,
    num_initial=num_initial,
    num_test=NUM_TEST,
    train_distribution=SAMPLING_DISTRIBUTION,
)

# Building the certification grid (X_certification)...
certification_grid_path = fnames.grid_npz(fnames.CERTIFICATION_GRIDS_ROOT, PROBLEM)
if not os.path.isfile(certification_grid_path):
    X_certification = build_grid(problem, fnames.CERTIFICATION_GRID)
    GridCache(fnames.CERTIFICATION_GRIDS_ROOT).save_grid(problem, **X_certification)
else:
    X_certification = load_grid(certification_grid_path)

points = (
    X_certification["X_pde"], X_certification["X_bc"],
    X_certification["X_ic"], X_certification["u_ic"],
)
X_ref, u_ref = problem.ref_data()
certificate = CERTIFICATES[PROBLEM](problem)


accepted = None
for attempt in range(MAX_ATTEMPTS):

    seed = parent_seed(attempt)
    attempt_dir = fnames.seed_dir(path, seed)
    ckpt_dir = fnames.ckpt_dir(attempt_dir)
    artifacts = TrainingArtifacts(attempt_dir)

    # Skip attempts that are already computed so a partial run can be resumed...
    if artifacts.is_done() and os.path.isfile(fnames.config_json(attempt_dir)):
        config = artifacts.load_config()
        print(f"[PARENT] seed {seed}: already computed (accepted={config['accepted']}).")
        if config["accepted"]:
            accepted = config
            break
        continue

    if artifacts.is_done():
        # Training finished but the verdict never reached disk: certify what is
        # persisted rather than paying for the run again.
        print(f"[PARENT] seed {seed}: trained but not certified.")
        problem = PROBLEMS[PROBLEM](
            num_domain=NUM_PDE_TRAINING,
            num_boundary=num_boundary,
            num_initial=num_initial,
            num_test=NUM_TEST,
            train_distribution=SAMPLING_DISTRIBUTION,
        )
        adam_model = build_model(
            problem, architecture, ACTIVATION, INITIALISER,
            load_state_dict(fnames.adam_ckpt(ckpt_dir)), compiled=True,
        )
        model = build_model(
            problem, architecture, ACTIVATION, INITIALISER,
            load_state_dict(fnames.best_lbfgs_ckpt(ckpt_dir)), compiled=True,
        )
        stop_reason = None
        l2_adam  = l2_relative_error(u_ref, adam_model.predict(X_ref))
        l2_lbfgs = l2_relative_error(u_ref, model.predict(X_ref))
        measurements = certificate.measure(model, points)

    else:
        # Setting the seed and directories...
        dde.config.set_random_seed(seed)
        os.makedirs(ckpt_dir, exist_ok=True)

        problem = PROBLEMS[PROBLEM](
            num_domain=NUM_PDE_TRAINING,
            num_boundary=num_boundary,
            num_initial=num_initial,
            num_test=NUM_TEST,
            train_distribution=SAMPLING_DISTRIBUTION,
        )

        if os.path.isfile(fnames.adam_ckpt(ckpt_dir)):
            # An earlier attempt already finished Adam (and its EARLY/LATE branch
            # snapshots) and got interrupted before L-BFGS: resume straight into
            # L-BFGS instead of re-paying for Adam.
            print(f"[PARENT] seed {seed}: found Adam checkpoint; resuming into L-BFGS.")
            ckpt_path, train_x_all = artifacts.load_adam_checkpoint()
            model = load_model(
                problem=problem, architecture=architecture, activation=ACTIVATION,
                initialiser=INITIALISER, optimiser="L-BFGS", ckpt_path=ckpt_path,
                train_points=train_x_all, seed=seed, restore_optimizer=False,
            )

            num_pde, num_bc, num_ic = count_collocation_points(model.data)
            expected_pde = NUM_PDE_TRAINING + RAR_ROUNDS * RAR_SAMPLES
            if num_pde != expected_pde:
                raise ValueError(
                    f"[PARENT] seed {seed} resumed with {num_pde} domain points, "
                    f"expected {expected_pde} (= {NUM_PDE_TRAINING} + {RAR_ROUNDS} x {RAR_SAMPLES})."
                )

            stop_reason = None
            rar = None
            losshistory_adam = artifacts.load_adam_loss_history()
            l2_adam = l2_relative_error(u_ref, model.predict(X_ref))
            print(f"[PARENT] seed {seed}: Adam l2 = {l2_adam:.4e} (restored from checkpoint).")

        else:
            # Building a fresh model for this attempt...
            print(f"[PARENT] seed {seed}: no Adam checkpoint found; training Adam from scratch.")
            net = dde.nn.FNN(architecture, ACTIVATION, INITIALISER)
            net = problem.apply_constraints(net)
            data = problem.pde_data()
            model = dde.Model(data, net)

            # Exploring with Adam + RAR-G, snapshotting the raw state at both branch
            # points along the way. The keeper only watches for a non-finite loss:
            # what Adam hands over is its final state, not its best one.
            rar = ResidualAdaptiveResampling(period=RAR_PERIOD, n_samples=RAR_SAMPLES)
            adam_keeper = BestModelKeeper(monitor="test")
            early_snapshot = ModelSnapshot(EARLY_BRANCH_ITERATION, rar)
            late_snapshot  = ModelSnapshot(LATE_BRANCH_ITERATION, rar)

            model.compile("adam", PARENT_LR)
            losshistory_adam, train_state = model.train(
                iterations=ADAM_ITERATIONS,
                callbacks=[rar, adam_keeper, early_snapshot, late_snapshot],
            )
            stop_reason = adam_keeper.stop_reason

            if stop_reason is not None:
                print(f"[PARENT] seed {seed}: Adam stopped ({stop_reason}); discarding this seed.")
                artifacts.save_loss_history(losshistory_adam, None)
                artifacts.save_rar_points(rar)
                artifacts.write_done_marker()
                artifacts.save_config(
                    training_regime=fnames.PARENT_DIR_NAME, problem=PROBLEM, arch=ARCH,
                    attempt=attempt, lr=PARENT_LR, seed=seed,
                    stop_reason=stop_reason, l2_adam=None, l2_lbfgs=None,
                    accepted=False, reason=stop_reason,
                )
                continue

            if len(rar.rounds) != RAR_ROUNDS:
                raise ValueError(
                    f"[PARENT] seed {seed} ran {len(rar.rounds)} RAR rounds, expected "
                    f"{RAR_ROUNDS} (= {ADAM_ITERATIONS} // {RAR_PERIOD})."
                )

            # Persisting both branch points: model, optimiser and the exact collocation
            # set in force there, so a child resumes the trajectory point for point.
            for tag, snapshot, branch_iteration in (
                (regimes.TRAINING_REGIME_EARLY, early_snapshot, EARLY_BRANCH_ITERATION),
                (regimes.TRAINING_REGIME_LATE, late_snapshot, LATE_BRANCH_ITERATION),
            ):
                net_state, opt_state, train_x_all, n_rar_batches = snapshot.state()
                artifacts.save_snapshot(
                    tag, net_state, opt_state, train_x_all,
                    n_rar_batches=n_rar_batches, branch_iteration=branch_iteration,
                    n_samples=RAR_SAMPLES, parent_seed=seed,
                )
                print(f"[PARENT] seed {seed}: saved '{tag}' snapshot at iteration "
                      f"{branch_iteration} ({n_rar_batches} RAR batch(es)).")

            artifacts.save_adam(model.net.state_dict(), model.opt.state_dict(), model.data.train_x_all)
            artifacts.save_loss_history(losshistory_adam, None)
            artifacts.save_rar_points(rar)
            l2_adam = l2_relative_error(u_ref, model.predict(X_ref))
            print(f"[PARENT] seed {seed}: Adam done, l2 = {l2_adam:.4e}")

            # Fine-tuning with L-BFGS. The parent's own L-BFGS model exists to certify
            # this trajectory; the children branch off the Adam snapshots, not off it.
            model.compile("L-BFGS")

        lbfgs_keeper = BestModelKeeper(monitor="test", save_optimizer_state=False)
        losshistory_lbfgs, train_state = model.train(
            iterations=LBFGS_ITERATIONS, callbacks=[lbfgs_keeper]
        )
        best_loss = lbfgs_keeper.restore_best()
        net_state, opt_state = lbfgs_keeper.best_state()
        artifacts.save_best(
            net_state, opt_state, fnames.LBFGS_TAG,
            lbfgs_keeper.best_epoch, best_loss, lbfgs_keeper.monitor,
        )
        l2_lbfgs = l2_relative_error(u_ref, model.predict(X_ref))
        print(f"[PARENT] seed {seed}: L-BFGS done, test loss = {best_loss:.4e}, "
              f"l2 = {l2_lbfgs:.4e}")

        # Saving...
        artifacts.save_all(
            losshistory_adam, losshistory_lbfgs, train_state, problem, model, rar, title
        )
        if RAR_PLOT and rar is not None:
            artifacts.save_rar_plots(model.data.geom, rar.rounds, title=title)

        # Mark complete only now that every artifact is on disk...
        artifacts.write_done_marker()

        measurements = certificate.measure(model, points)

    # Certifying the trained seed. This is the only guardrail the children get:
    # a parent that lands physically is assumed to carry its children with it.
    verdict = certificate.verdict(measurements, finished=stop_reason is None)
    config = {
        "training_regime": fnames.PARENT_DIR_NAME, "problem": PROBLEM, "arch": ARCH,
        "attempt": attempt, "lr": PARENT_LR, "seed": seed,
        "stop_reason": stop_reason, "l2_adam": l2_adam, "l2_lbfgs": l2_lbfgs,
    }
    config.update(measurements)
    config.update(verdict)
    artifacts.save_config(**config)

    print(f"[PARENT] seed {seed}: accepted={verdict['accepted']} (reason={verdict['reason']}).")
    if verdict["accepted"]:
        accepted = config
        break

if accepted is None:
    raise RuntimeError(
        f"[PARENT] {PROBLEM}/{ARCH}: no attempt passed the certificate after "
        f"{MAX_ATTEMPTS} seeds; early and late have no trajectory to branch from."
    )

print(f"[PARENT] {PROBLEM}/{ARCH} -> seed {accepted['seed']} accepted; "
      f"early and late can now branch from it.")
