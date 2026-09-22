import os
os.environ["DDE_BACKEND"] = "pytorch"

import warnings

import torch
import libraries.deepxde as dde
import matplotlib
matplotlib.use("Agg")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INDEP] Using device: {DEVICE}")

from equations.cauchy_problem import CauchyProblemHC
from equations.cauchy_certificate import CERTIFICATES
from utilities.evaluation import l2_relative_error
from utilities.grids import build_grid
from utilities.persistence import (
    build_model, load_grid, load_model, load_state_dict,
    GridCache, TrainingArtifacts,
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
)
from configuration.determinism import N_CHILDREN, MAX_ATTEMPTS, ingredient_seed
from configuration import file_names as fnames
from configuration import regimes


######################################################################
PROBLEM              = "burgers"
ARCH                 = "A2"

INGREDIENTS_SELECTED = range(0, 8)
FLOAT64              = True
######################################################################

PROBLEM              = env_str("PINN_PROBLEM", PROBLEM)
ARCH                 = env_str("PINN_ARCH", ARCH)
INGREDIENTS_SELECTED = env_range("PINN_INGREDIENTS_SELECTED", INGREDIENTS_SELECTED)
FLOAT64              = env_bool("PINN_FLOAT64", FLOAT64)

TRAINING_REGIME = regimes.TRAINING_REGIME_INDEPENDENT
RAR_ROUNDS      = ADAM_ITERATIONS // RAR_PERIOD

if FLOAT64:
    print("[INDEP] Using float64 precision.")
    dde.config.set_default_float("float64")

validate_run_params(PROBLEM, ARCH, training_regime=TRAINING_REGIME)
validate_seeds_selected(INGREDIENTS_SELECTED, range(N_CHILDREN), training_regime=TRAINING_REGIME)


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
            print(f"[INDEP] ingredient {ingredient}, seed {seed}: already computed "
                  f"(accepted={config['accepted']}).")
            if config["accepted"]:
                accepted = config
                break
            continue

        if artifacts.is_done():
            # Training finished but the verdict never reached disk: certify what is
            # persisted rather than paying for the run again.
            print(f"[INDEP] ingredient {ingredient}, seed {seed}: trained but not certified.")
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
                # An earlier attempt already finished Adam and got interrupted before
                # L-BFGS: resume straight into L-BFGS instead of re-paying for Adam.
                print(f"[INDEP] ingredient {ingredient}, seed {seed}: found Adam "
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
                        f"[INDEP] seed {seed} resumed with {num_pde} domain points, "
                        f"expected {expected_pde} (= {NUM_PDE_TRAINING} + {RAR_ROUNDS} x {RAR_SAMPLES})."
                    )

                stop_reason = None
                rar = None
                losshistory_adam = artifacts.load_adam_loss_history()
                l2_adam = l2_relative_error(u_ref, model.predict(X_ref))
                print(f"[INDEP] ingredient {ingredient}, seed {seed}: Adam l2 = "
                      f"{l2_adam:.4e} (restored from checkpoint).")

            else:
                # Building a fresh model for this attempt...
                print(f"[INDEP] ingredient {ingredient}, seed {seed}: no Adam "
                      f"checkpoint found; training Adam from scratch.")
                net = dde.nn.FNN(architecture, ACTIVATION, INITIALISER)
                net = problem.apply_constraints(net)
                data = problem.pde_data()
                model = dde.Model(data, net)

                # Exploring with Adam + RAR-G. The keeper only watches for a non-finite
                # loss here: what Adam hands over is its final state, not its best one.
                rar = ResidualAdaptiveResampling(period=RAR_PERIOD, n_samples=RAR_SAMPLES)
                adam_keeper = BestModelKeeper(monitor="test")

                model.compile("adam", lr)
                losshistory_adam, train_state = model.train(
                    iterations=ADAM_ITERATIONS, callbacks=[rar, adam_keeper]
                )
                stop_reason = adam_keeper.stop_reason

                if stop_reason is not None:
                    print(f"[INDEP] ingredient {ingredient}, seed {seed}: Adam stopped "
                          f"({stop_reason}); discarding this seed.")
                    artifacts.save_loss_history(losshistory_adam, None)
                    artifacts.save_rar_points(rar)
                    artifacts.write_done_marker()
                    artifacts.save_config(
                        training_regime=TRAINING_REGIME, problem=PROBLEM, arch=ARCH,
                        ingredient=ingredient, attempt=attempt, rho=rho, lr=lr, seed=seed,
                        stop_reason=stop_reason, l2_adam=None, l2_lbfgs=None,
                        accepted=False, reason=stop_reason,
                    )
                    continue

                if len(rar.rounds) != RAR_ROUNDS:
                    raise ValueError(
                        f"[INDEP] seed {seed} ran {len(rar.rounds)} RAR rounds, expected "
                        f"{RAR_ROUNDS} (= {ADAM_ITERATIONS} // {RAR_PERIOD})."
                    )

                artifacts.save_adam(model.net.state_dict(), model.opt.state_dict(), model.data.train_x_all)
                artifacts.save_loss_history(losshistory_adam, None)
                artifacts.save_rar_points(rar)
                l2_adam = l2_relative_error(u_ref, model.predict(X_ref))
                print(f"[INDEP] ingredient {ingredient}, seed {seed}: Adam done, l2 = {l2_adam:.4e}")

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
            print(f"[INDEP] ingredient {ingredient}, seed {seed}: L-BFGS done, "
                  f"test loss = {best_loss:.4e}, l2 = {l2_lbfgs:.4e}")

            # Saving...
            artifacts.save_all(
                losshistory_adam, losshistory_lbfgs, train_state, problem, model, rar, title
            )
            if RAR_PLOT and rar is not None:
                artifacts.save_rar_plots(model.data.geom, rar.rounds, title=title)

            # Mark complete only now that every artifact is on disk...
            artifacts.write_done_marker()

            measurements = certificate.measure(model, points)

        # Certifying the trained seed...
        verdict = certificate.verdict(measurements, finished=stop_reason is None)
        config = {
            "training_regime": TRAINING_REGIME, "problem": PROBLEM, "arch": ARCH,
            "ingredient": ingredient, "attempt": attempt, "rho": rho, "lr": lr, "seed": seed,
            "stop_reason": stop_reason, "l2_adam": l2_adam, "l2_lbfgs": l2_lbfgs,
        }
        config.update(measurements)
        config.update(verdict)
        artifacts.save_config(**config)

        print(f"[INDEP] ingredient {ingredient}, seed {seed}: accepted={verdict['accepted']} "
              f"(reason={verdict['reason']}).")
        if verdict["accepted"]:
            accepted = config
            break

    if accepted is None:
        warnings.warn(
            f"[INDEP] ingredient {ingredient}: no attempt passed the certificate after "
            f"{MAX_ATTEMPTS} seeds; it will be missing from ingredients.csv."
        )
        continue
