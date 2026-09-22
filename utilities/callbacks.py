import copy

import libraries.deepxde as dde
import numpy as np

from .sampling import rar_g


class BestModelKeeper(dde.callbacks.Callback):
    """
    Keeps the network (and, unless disabled, optimiser) weights that
    reached the lowest finite loss over a `model.train` run and reinstates
    them when it ends, so a phase whose steps diverge or overflow to NaN
    (as L-BFGS occasionally does on stiff PINN losses) can never leave
    behind a model worse than the one it started from.

    Training stops early on a non-finite monitored loss L_t, on a loss
    that has blown up relative to the best seen so far, or on a loss that
    has stopped moving altogether (PyTorch's L-BFGS silently no-ops once
    its internal tolerance_grad/tolerance_change trip, so the outer loop
    would otherwise burn through the rest of its iteration budget doing
    nothing):

        stop  <=>  not isfinite(L_t)
                or  L_t > explode_factor * best_L   (explode_factor is not None)
                or  L_t repeats bit-for-bit for stall_patience checks in a row

    Nothing is written to disk: the kept weights are exposed through
    `best_state` for the calling script to persist.
    """

    def __init__(self, monitor: str = "test", stop_on_nan: bool = True, save_optimizer_state: bool = True,
                 explode_factor: float = 1e4, stall_patience: int = 3):
        super().__init__()
        if monitor not in ("test", "train"):
            raise ValueError("monitor must be 'test' or 'train'")
        self.monitor = monitor
        self.stop_on_nan = stop_on_nan
        self.save_optimizer_state = save_optimizer_state
        self.explode_factor = explode_factor
        self.stall_patience = stall_patience
        self.best_loss = np.inf
        self.best_epoch = None
        self.stop_reason = None
        self.stop_epoch = None
        self.loss_history = []
        self.__best_net = None
        self.__best_opt = None
        self.__n_evals = 0
        self.__last_loss = None
        self.__stall_count = 0


    def _current_loss(self) -> float:
        """
        Returns:
            Total monitored loss of the current step -- the held-out test
            loss by default, since the training loss is inflated by the
            high-residual RAR anchors and is a poorer selection signal.
        """
        losses = (self.model.train_state.loss_test if self.monitor == "test"
                  else self.model.train_state.loss_train)
        return float(np.sum(losses))


    def _capture(self) -> None:
        """
        Snapshots the current network weights in memory, and the optimiser
        weights too unless `save_optimizer_state` is False.
        """
        self.__best_net = copy.deepcopy(self.model.net.state_dict())
        self.__best_opt = copy.deepcopy(self.model.opt.state_dict()) if self.save_optimizer_state else None
        self.best_epoch = self.model.train_state.epoch


    def on_train_begin(self):
        loss = self._current_loss()
        if np.isfinite(loss):
            self.best_loss = loss
            self._capture()
        else:
            # A degenerate starting point must never become the "best":
            # leaving nothing captured lets restore_best() fall through.
            self.best_loss = np.inf
        self.__n_evals = len(self.model.losshistory.steps)


    def on_epoch_end(self):
        n_evals = len(self.model.losshistory.steps)
        if n_evals == self.__n_evals:
            return
        self.__n_evals = n_evals

        loss = self._current_loss()

        if not np.isfinite(loss):
            if self.stop_on_nan:
                self._stop_training(loss, "nonfinite")
            return

        if (self.explode_factor is not None and self.best_loss > 0
                and loss > self.explode_factor * self.best_loss):
            self._stop_training(loss, "exploded")
            return

        if self.stall_patience is not None:
            if loss == self.__last_loss:
                self.__stall_count += 1
                if self.__stall_count >= self.stall_patience:
                    self._stop_training(loss, "stalled")
                    return
            else:
                self.__stall_count = 0
            self.__last_loss = loss

        if loss < self.best_loss:
            self.best_loss = loss
            self._capture()

        self.loss_history.append(loss)


    def _stop_training(self, loss: float, reason: str) -> None:
        """
        Records the stop reason and halts the run, keeping the best
        weights captured so far.
        """
        self.stop_reason = reason
        self.stop_epoch = self.model.train_state.epoch
        print(f"[KEEPER] Stopping training ({reason}, loss={loss:.4e}) at epoch "
              f"{self.stop_epoch} (best {self.best_loss:.4e}); best kept.")
        self.model.stop_training = True


    def restore_best(self) -> float:
        """
        Loads the retained best weights back into the model.

        Returns:
            The lowest finite monitored loss seen over the run, or
            infinity if no finite step was ever captured.
        """
        if self.__best_net is None:
            print("[KEEPER] No finite checkpoint captured; nothing restored.")
            return self.best_loss

        self.model.net.load_state_dict(self.__best_net)
        if self.__best_opt is not None:
            self.model.opt.load_state_dict(self.__best_opt)
        return self.best_loss


    def best_state(self):
        """
        Returns:
            (net_state_dict, opt_state_dict) of the kept best step, for the
            caller to persist. Both are None when no finite step was ever
            captured; the optimiser one is also None when
            `save_optimizer_state` is False.
        """
        return self.__best_net, self.__best_opt


class ResidualAdaptiveResampling(dde.callbacks.Callback):
    """
    Adds `n_samples` high-residual collocation points every `period`
    iterations (RAR-G, see `utilities.sampling.rar_g`). Rounds fire on the
    global iteration grid:

        round at t  <=>  t % period == 0,  t = iter_offset + 1, ...

    Keeps the added batches in memory only; persisting and plotting them is
    the calling script's job.
    """

    def __init__(self, period: int, n_samples: int, iter_offset: int = 0):
        super().__init__()
        self.period = period
        self.n_samples = n_samples

        self.__iter = iter_offset   # Nonzero when resuming a run mid-schedule (e.g. early-branch
                                    # children branching at t_b): keeps RAR rounds on the
                                    # global iteration grid.
        self.__rounds = []
        self.__initial_train_points = None


    @property
    def initial_train_points(self):
        """
        Returns:
            The whole collocation set present before this run's first
            resampling, verbatim. For a child resuming from a branch
            snapshot it already carries the inherited anchors, which
            deepxde keeps at the front of `train_x_all`.
        """
        return self.__initial_train_points


    @property
    def rounds(self):
        """
        Returns:
            List of (iteration, X_new) pairs, one per round run, in the
            order they were added. The iteration is on the global grid, so
            a resumed run reports the parent's numbering.
        """
        return list(self.__rounds)


    def on_train_begin(self):
        self.__initial_train_points = self.model.data.train_x_all.copy()


    def on_epoch_end(self):

        self.__iter += 1
        data = self.model.data

        if self.__iter % self.period == 0:

            print(f"[RAR] Resampling {self.n_samples} points at iteration {self.__iter}...")

            error, X_new = rar_g(
                self.model,
                data.geom,
                data.pde,
                self.n_samples,
                data.train_distribution,
            )
            data.add_anchors(X_new)
            self.__rounds.append((self.__iter, X_new))

            print(f"[RAR] Residual over {len(error)} candidates "
                  f"(mean={error.mean():.4e}, max={error.max():.4e})")
            print(f"[RAR] Added {len(X_new)} points "
                  f"(train_x_all is now {len(data.train_x_all)} points)")


class ModelSnapshot(dde.callbacks.Callback):
    """
    Captures the network and optimiser weights, the whole collocation set
    and the number of RAR batches added so far, at one fixed target epoch
    during a train run. Held in memory only; the calling script persists it.
    """

    def __init__(self, target_epoch: int, rar: ResidualAdaptiveResampling):
        super().__init__()
        self.target_epoch = target_epoch
        self._rar = rar
        self.__net_state = None
        self.__opt_state = None
        self.__train_x_all = None
        self.__n_rar_batches = None


    def on_epoch_end(self):
        if self.__net_state is None and self.model.train_state.epoch == self.target_epoch:
            self.__net_state = copy.deepcopy(self.model.net.state_dict())
            self.__opt_state = copy.deepcopy(self.model.opt.state_dict())
            self.__train_x_all = self.model.data.train_x_all.copy()
            self.__n_rar_batches = len(self._rar.rounds)
            print(f"[SNAPSHOT] Captured state at epoch {self.target_epoch} "
                  f"({self.__n_rar_batches} RAR batch(es), "
                  f"{len(self.__train_x_all)} collocation points).")


    def state(self):
        """
        Returns:
            (net_state_dict, opt_state_dict, train_x_all, n_rar_batches)
            captured at `target_epoch`.

        Raises:
            RuntimeError: If `target_epoch` was never reached.
        """
        if self.__net_state is None:
            raise RuntimeError(
                f"ModelSnapshot never reached its target epoch ({self.target_epoch})."
            )
        return self.__net_state, self.__opt_state, self.__train_x_all, self.__n_rar_batches
