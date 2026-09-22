import os
os.environ["DDE_BACKEND"] = "pytorch"

import warnings

import torch
import libraries.deepxde as dde
import matplotlib
matplotlib.use("Agg")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[CHILD] Using device: {DEVICE}")

from equations.cauchy_problem import CauchyProblemHC
from utilities.evaluation import l2_relative_error
from utilities.persistence import (
    build_model, load_model, load_state_dict,
    TrainingArtifacts,
)
from utilities.plot import build_plot_title
from utilities.sampling import count_collocation_points
from utilities.callbacks import BestModelKeeper, ResidualAdaptiveResampling
from utilities.entrypoint import (
    env_str, env_bool, env_range,
    validate_run_params, validate_seeds_selected,
)
from configuration.architectures import ARCHITECTURES, PROBLEMS
from configuration.hyperparameters import (
    ACTIVATION, INITIALISER, LR_BASE, RHO_GRID,
    NUM_PDE_TRAINING, NUM_BC_TRAINING, NUM_IC_TRAINING, NUM_TEST, SAMPLING_DISTRIBUTION,
    RAR_PERIOD, RAR_SAMPLES, RAR_PLOT,
    ADAM_ITERATIONS, LBFGS_ITERATIONS,
    EARLY_BRANCH_ITERATION, LATE_BRANCH_ITERATION,
)
from configuration.determinism import N_CHILDREN, MAX_ATTEMPTS, ingredient_seed, parent_seed
from configuration import file_names as fnames
from configuration import regimes


######################################################################
PROBLEM              = "burgers"
ARCH                 = "A2"
TRAINING_REGIME      = regimes.TRAINING_REGIME_EARLY

INGREDIENTS_SELECTED = range(0, 8)
FLOAT64              = True
######################################################################

PROBLEM              = env_str("PINN_PROBLEM", PROBLEM)
ARCH                 = env_str("PINN_ARCH", ARCH)
TRAINING_REGIME      = env_str("PINN_TRAINING_REGIME", TRAINING_REGIME)
INGREDIENTS_SELECTED = env_range("PINN_INGREDIENTS_SELECTED", INGREDIENTS_SELECTED)
FLOAT64              = env_bool("PINN_FLOAT64", FLOAT64)

RAR_ROUNDS = ADAM_ITERATIONS // RAR_PERIOD

if FLOAT64:
    print("[CHILD] Using float64 precision.")
    dde.config.set_default_float("float64")

validate_run_params(PROBLEM, ARCH, training_regime=TRAINING_REGIME)
validate_seeds_selected(INGREDIENTS_SELECTED, range(N_CHILDREN), training_regime=TRAINING_REGIME)

# Checking if every hyperparameter makes sense...
if TRAINING_REGIME == regimes.TRAINING_REGIME_INDEPENDENT:
    raise ValueError(
        "Run pipeline/training/independent.py instead."
    )

BRANCH_ITERATION = (
    EARLY_BRANCH_ITERATION if TRAINING_REGIME == regimes.TRAINING_REGIME_EARLY
    else LATE_BRANCH_ITERATION
)
CHILD_ADAM_ITERATIONS = ADAM_ITERATIONS - BRANCH_ITERATION

if not 0 < BRANCH_ITERATION < ADAM_ITERATIONS:
    raise ValueError(
        f"Branch iteration for '{TRAINING_REGIME}' ({BRANCH_ITERATION}) must lie strictly "
        f"between 0 and ADAM_ITERATIONS ({ADAM_ITERATIONS})."
    )


# Setting up the problem (equation + architecture)...
is_hc = issubclass(PROBLEMS[PROBLEM], CauchyProblemHC)
num_boundary = 0 if is_hc else NUM_BC_TRAINING
num_initial  = 0 if is_hc else NUM_IC_TRAINING

architecture = ARCHITECTURES[ARCH]
path = fnames.ingredients_dir(TRAINING_REGIME, PROBLEM, ARCH)
os.makedirs(path, exist_ok=True)
title = build_plot_title(TRAINING_REGIME, PROBLEM, ARCH)

problem = PROBLEMS[PROBLEM](
    num_domain=NUM_PDE_TRAINING,
    num_boundary=num_boundary,
    num_initial=num_initial,
    num_test=NUM_TEST,
    train_distribution=SAMPLING_DISTRIBUTION,
)
X_ref, u_ref = problem.ref_data()


# Locating the accepted parent. child.py never trains one: the parent is shared by
# early and late, so training it here would duplicate it.
parent_root = fnames.parent_ingredients_dir(PROBLEM, ARCH)
parent_attempt_dir = None
for attempt in range(MAX_ATTEMPTS):
    candidate = fnames.seed_dir(parent_root, parent_seed(attempt))
    parent_artifacts = TrainingArtifacts(candidate)
    if not parent_artifacts.is_done() or not os.path.isfile(fnames.config_json(candidate)):
        continue
    if parent_artifacts.load_config()["accepted"]:
        parent_attempt_dir = candidate
        break

if parent_attempt_dir is None:
    raise FileNotFoundError(
        f"No accepted parent under {parent_root}; run pipeline/training/parent.py for "
        f"{PROBLEM}/{ARCH} first."
    )

parent_ckpt, train_points, n_parent_batches = TrainingArtifacts(parent_attempt_dir).load_snapshot(
    TRAINING_REGIME
)
inherited_anchors = train_points[:n_parent_batches * RAR_SAMPLES]
print(f"[CHILD] {TRAINING_REGIME}: branching at iteration {BRANCH_ITERATION} from "
      f"{parent_ckpt} ({n_parent_batches} inherited RAR batch(es), "
      f"{len(train_points)} collocation points).")


rows = []
for ingredient in INGREDIENTS_SELECTED:

    rho = RHO_GRID[ingredient]
    lr  = LR_BASE * rho
    ingredient_dir = fnames.lr_dir(path, lr)
    accepted = None

    for attempt in range(MAX_ATTEMPTS):

        seed = ingredient_seed(TRAINING_REGIME, ingredient, attempt)
        attempt_dir = fnames.seed_dir(ingredient_dir, seed)
        ckpt_dir = fnames.ckpt_dir(attempt_dir)
        artifacts = TrainingArtifacts(attempt_dir)

        # Skip attempts that are already computed so a partial run can be resumed...
        if artifacts.is_done() and os.path.isfile(fnames.config_json(attempt_dir)):
            config = artifacts.load_config()
            print(f"[CHILD] ingredient {ingredient}, seed {seed}: already computed "
                  f"(accepted={config['accepted']}).")
            if config["accepted"]:
                accepted = config
                break
            continue

        if artifacts.is_done():
            # Training finished but the record never reached disk: re-measure what is
            # persisted rather than paying for the run again.
            print(f"[CHILD] ingredient {ingredient}, seed {seed}: trained but not recorded.")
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

        else:
            os.makedirs(ckpt_dir, exist_ok=True)

            problem = PROBLEMS[PROBLEM](
                num_domain=NUM_PDE_TRAINING,
                num_boundary=num_boundary,
                num_initial=num_initial,
                num_test=NUM_TEST,
                train_distribution=SAMPLING_DISTRIBUTION,
            )

            if os.path.isfile(fnames.adam_ckpt(ckpt_dir)):
                # This child already finished its own Adam phase and got interrupted
                # before L-BFGS: resume straight into L-BFGS instead of re-paying for
                # both the parent-branch load and the child's own Adam rounds.
                print(f"[CHILD] ingredient {ingredient}, seed {seed}: found Adam "
                      f"checkpoint; resuming into L-BFGS.")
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
                        f"[CHILD] seed {seed} resumed with {num_pde} domain points, "
                        f"expected {expected_pde} (= {NUM_PDE_TRAINING} + {RAR_ROUNDS} x {RAR_SAMPLES})."
                    )

                stop_reason = None
                rar = None
                losshistory_adam = artifacts.load_adam_loss_history()
                l2_adam = l2_relative_error(u_ref, model.predict(X_ref))
                print(f"[CHILD] ingredient {ingredient}, seed {seed}: Adam l2 = "
                      f"{l2_adam:.4e} (restored from checkpoint).")

            else:
                # Resuming the parent's trajectory: weights, optimiser state and the exact
                # collocation set it held at the branch iteration.
                model = load_model(
                    problem=problem,
                    architecture=architecture,
                    activation=ACTIVATION,
                    initialiser=INITIALISER,
                    optimiser="adam",
                    ckpt_path=parent_ckpt,
                    lr=lr,
                    seed=seed,
                    train_points=train_points,
                )

                num_pde, num_bc, num_ic = count_collocation_points(model.data)
                expected_pde = NUM_PDE_TRAINING + n_parent_batches * RAR_SAMPLES
                if num_pde != expected_pde:
                    raise ValueError(
                        f"[CHILD] seed {seed} inherited {num_pde} domain points, expected "
                        f"{expected_pde} (= {NUM_PDE_TRAINING} + {n_parent_batches} x {RAR_SAMPLES})."
                    )
                print(f"[CHILD] ingredient {ingredient}, seed {seed}: inherited num_pde={num_pde}, "
                      f"num_bc={num_bc}, num_ic={num_ic}")

                # Completing Adam with the child's own RAR rounds. The offset keeps them on
                # the parent's iteration grid, so the RAR budget totals RAR_ROUNDS either way.
                rar = ResidualAdaptiveResampling(
                    period=RAR_PERIOD, n_samples=RAR_SAMPLES, iter_offset=BRANCH_ITERATION,
                )
                adam_keeper = BestModelKeeper(monitor="test")

                losshistory_adam, train_state = model.train(
                    iterations=CHILD_ADAM_ITERATIONS, callbacks=[rar, adam_keeper]
                )
                stop_reason = adam_keeper.stop_reason

                if stop_reason is not None:
                    print(f"[CHILD] ingredient {ingredient}, seed {seed}: Adam stopped "
                          f"({stop_reason}); discarding this seed.")
                    artifacts.save_loss_history(losshistory_adam, None)
                    artifacts.save_rar_points(rar)
                    artifacts.write_done_marker()
                    artifacts.save_config(
                        training_regime=TRAINING_REGIME, problem=PROBLEM, arch=ARCH,
                        ingredient=ingredient, attempt=attempt, rho=rho, lr=lr, seed=seed,
                        branch_iteration=BRANCH_ITERATION, n_parent_batches=n_parent_batches,
                        stop_reason=stop_reason, l2_adam=None, l2_lbfgs=None,
                        accepted=False, reason=stop_reason,
                    )
                    continue

                n_rounds = n_parent_batches + len(rar.rounds)
                if n_rounds != RAR_ROUNDS:
                    raise ValueError(
                        f"[CHILD] seed {seed} ran {n_parent_batches} inherited + {len(rar.rounds)} own "
                        f"RAR rounds = {n_rounds}, expected {RAR_ROUNDS} "
                        f"(= {ADAM_ITERATIONS} // {RAR_PERIOD})."
                    )

                artifacts.save_adam(model.net.state_dict(), model.opt.state_dict(), model.data.train_x_all)
                artifacts.save_loss_history(losshistory_adam, None)
                artifacts.save_rar_points(rar)
                l2_adam = l2_relative_error(u_ref, model.predict(X_ref))
                print(f"[CHILD] ingredient {ingredient}, seed {seed}: Adam done, l2 = {l2_adam:.4e}")

                # Fine-tuning with L-BFGS. This phase is convergence, not exploration, so
                # its best model is what we keep; its optimiser state is not persisted.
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
            print(f"[CHILD] ingredient {ingredient}, seed {seed}: L-BFGS done, "
                  f"test loss = {best_loss:.4e}, l2 = {l2_lbfgs:.4e}")

            # Saving...
            artifacts.save_all(
                losshistory_adam, losshistory_lbfgs, train_state, problem, model, rar, title
            )
            if RAR_PLOT and rar is not None:
                artifacts.save_rar_plots(
                    model.data.geom, rar.rounds, inherited_anchors=inherited_anchors, title=title
                )

            # Mark complete only now that every artifact is on disk...
            artifacts.write_done_marker()

        # No physical certificate for the children: the parent already passed it, and
        # a finite Adam run is the only guardrail they get.
        config = {
            "training_regime": TRAINING_REGIME, "problem": PROBLEM, "arch": ARCH,
            "ingredient": ingredient, "attempt": attempt, "rho": rho, "lr": lr, "seed": seed,
            "branch_iteration": BRANCH_ITERATION, "n_parent_batches": n_parent_batches,
            "stop_reason": stop_reason, "l2_adam": l2_adam, "l2_lbfgs": l2_lbfgs,
            "accepted": stop_reason is None, "reason": stop_reason,
        }
        artifacts.save_config(**config)

        if config["accepted"]:
            accepted = config
            break

    if accepted is None:
        warnings.warn(
            f"[CHILD] ingredient {ingredient}: no attempt completed Adam after "
            f"{MAX_ATTEMPTS} seeds; it will be missing from ingredients.csv."
        )
        continue
