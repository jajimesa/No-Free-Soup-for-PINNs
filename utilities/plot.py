import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import libraries.deepxde as dde

from equations.cauchy_problem import CauchyProblem

plt.rcParams["mathtext.fontset"] = "cm"


def build_plot_title(training_regime: str, problem: str, arch: str) -> str:
    """
    Small identifying tag for a solution plot's corner: which training
    regime, problem and architecture it belongs to. The same triple
    identifies a single training run and a soup/ensemble alike, so this
    covers both.

    Args:
        training_regime: Training regime the run/soup was built under, e.g.
            `regimes.TRAINING_REGIME_INDEPENDENT`.
        problem: Problem key, e.g. "burgers".
        arch: Architecture key, e.g. "A2".

    Returns:
        The tag string, ready to hand to `Plotter.plot`/`plot_solution`.
    """
    return f"{training_regime} / {problem} / {arch}"


class Plotter:

    @staticmethod
    def _show():
        """
        Shows the current figure, or silently closes it on a non-interactive
        backend (e.g. headless Agg) to avoid matplotlib's "cannot be shown"
        warning.
        """
        if matplotlib.get_backend().lower() == "agg":
            plt.close("all")
        else:
            Plotter._show()


    @staticmethod
    def _heatmap(fig, ax, x_vals, t_vals, U, title, cmap, labels=("x", "t"), **pcolor_kwargs):
        im = ax.pcolormesh(x_vals, t_vals, U, cmap=cmap, shading="auto", **pcolor_kwargs)
        fig.colorbar(im, ax=ax)
        ax.set_xlabel(f"${labels[0]}$")
        ax.set_ylabel(f"${labels[1]}$")
        ax.set_title(title)


    @staticmethod
    def plot(
        problem: CauchyProblem,
        model=None,
        save_path: str = None,
        title: str = None,
        model_label: str = "PINN",
    ):
        """
        Plots the reference solution, and the model's prediction and error
        against it if a model is given.

        Args:
            problem: Cauchy problem to plot the reference solution for.
            model: Trained model to plot predictions and error for; if
                None, only the reference solution is plotted.
            save_path: File path to save the figure to; not saved if None.
            title: Small training_regime/problem/arch tag (see `build_plot_title`)
                drawn in the top-right corner; omitted if None.
            model_label: How to caption the prediction panel, e.g. "PINN"
                for a single trained model, or "naive/uniform" for a soup
                (its soup_regime/soup_type).
        """
        X_ref, u_ref = problem.ref_data()
        x_vals = np.unique(X_ref[:, 0])
        t_vals = np.unique(X_ref[:, 1])
        nx_pts, nt_pts = len(x_vals), len(t_vals)

        names = problem.output_names
        n     = problem.n_outputs
        labels = problem.axis_labels

        if model is None:
            fig, axes = plt.subplots(1, n, figsize=(6 * n, 4), squeeze=False)
            for k in range(n):
                U = u_ref[:, k].reshape(nt_pts, nx_pts)
                Plotter._heatmap(fig, axes[0, k], x_vals, t_vals, U, rf"${names[k]}^{{*}}$  (reference)", "RdBu_r", labels=labels)
        else:
            u_pred = model.predict(X_ref)
            fig, axes = plt.subplots(n, 3, figsize=(18, 4 * n), squeeze=False)
            for k in range(n):
                name = names[k]
                U_ref   = u_ref[:, k].reshape(nt_pts, nx_pts)
                U_pred  = u_pred[:, k].reshape(nt_pts, nx_pts)
                abs_err = np.abs(U_pred - U_ref)
                Plotter._heatmap(fig, axes[k, 0], x_vals, t_vals, U_ref,  rf"${name}^{{*}}$  (reference)", "RdBu_r", labels=labels)
                Plotter._heatmap(fig, axes[k, 1], x_vals, t_vals, U_pred, rf"${name}$  ({model_label})", "RdBu_r", labels=labels)
                Plotter._heatmap(fig, axes[k, 2], x_vals, t_vals, abs_err, rf"$|{name} - {name}^{{*}}|$", "magma_r", labels=labels)

        if title:
            fig.text(0.99, 0.99, title, ha="right", va="top", fontsize=12, color="dimgray")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
        Plotter._show()


    @staticmethod
    def plot_magnitude(
        problem: CauchyProblem,
        model,
        save_path: str = None,
        title: str = None,
        model_label: str = "PINN",
    ):
        """
        Plots the complex-magnitude |u| = sqrt(h^2 + v^2) of the reference
        solution, the model's prediction, and their absolute error, for
        complex-valued problems predicting [real, imag] parts.

        Args:
            problem: Complex-valued Cauchy problem to plot.
            model: Trained model to predict |u| for.
            save_path: File path to save the figure to; not saved if None.
            title: Small training_regime/problem/arch tag (see `build_plot_title`)
                drawn in the top-right corner; omitted if None.
            model_label: How to caption the prediction panel, e.g. "PINN"
                for a single trained model, or "naive/uniform" for a soup
                (its soup_regime/soup_type).
        """
        X_ref, u_ref = problem.ref_data()
        x_vals = np.unique(X_ref[:, 0])
        t_vals = np.unique(X_ref[:, 1])
        nx_pts, nt_pts = len(x_vals), len(t_vals)

        u_pred = model.predict(X_ref)
        mag_ref  = np.sqrt(u_ref[:, 0] ** 2 + u_ref[:, 1] ** 2).reshape(nt_pts, nx_pts)
        mag_pred = np.sqrt(u_pred[:, 0] ** 2 + u_pred[:, 1] ** 2).reshape(nt_pts, nx_pts)
        abs_err  = np.abs(mag_pred - mag_ref)

        labels = problem.axis_labels
        fig, axes = plt.subplots(1, 3, figsize=(18, 4))
        Plotter._heatmap(fig, axes[0], x_vals, t_vals, mag_ref,  r"$|u|^{*}$  (reference)", "viridis", labels=labels)
        Plotter._heatmap(fig, axes[1], x_vals, t_vals, mag_pred, rf"$|u|$  ({model_label})", "viridis", labels=labels)
        Plotter._heatmap(fig, axes[2], x_vals, t_vals, abs_err, r"$||u| - |u|^{*}|$", "magma_r", labels=labels)

        plt.tight_layout()

        if title:
            fig.text(0.99, 0.99, title, ha="right", va="top", fontsize=12, color="dimgray")

        if save_path:
            plt.savefig(save_path, dpi=300)
        Plotter._show()


    @staticmethod
    def plot_solution(
        problem: CauchyProblem,
        model,
        save_dir: str,
        stem: str,
        title: str = None,
        model_label: str = "PINN",
    ):
        """
        Saves a model's solution plot into `save_dir`, plus a |u| magnitude
        plot for complex-valued problems.

        Args:
            problem: Cauchy problem the model was trained on.
            model: Trained model to plot predictions and error for.
            save_dir: Directory the figures are written to.
            stem: File name stem the "_solution"/"_magnitude" suffixes are
                appended to.
            title: Small training_regime/problem/arch tag (see `build_plot_title`)
                forwarded to both plots; omitted if None.
            model_label: How to caption the prediction panel; forwarded to
                both plots. See `plot`.
        """
        Plotter.plot(
            problem, model=model, save_path=os.path.join(save_dir, f"{stem}_solution.png"),
            title=title, model_label=model_label,
        )
        if problem.is_complex:
            Plotter.plot_magnitude(
                problem, model=model, save_path=os.path.join(save_dir, f"{stem}_magnitude.png"),
                title=title, model_label=model_label,
            )


    @staticmethod
    def plot_training_history(loss_history):
        """
        Wraps DeepXDE's built-in loss-history plot.

        Args:
            loss_history: DeepXDE loss history to plot.
        """
        dde.utils.plot_loss_history(loss_history)
        Plotter._show()


    @staticmethod
    def plot_rar(geom, X_new, X_old=None, iter=None, save_dir=None, fname=None, title=None):
        """
        Plots RAR-sampled points over the problem domain, highlighting the
        newest batch (red) against previously added ones (gray).

        Args:
            geom: Domain geometry to draw as background.
            X_new: Newest batch of sampled points.
            X_old: Previously added points; not plotted if None.
            iter: Epoch number the batch was added at, used in the title
                and (unless `fname` is given) the file name.
            save_dir: Directory to save the figure to; not saved if None.
            fname: File name stem (without extension) to save under; falls
                back to `rar_epoch_{iter}` when None.
            title: Small training_regime/problem/arch tag (see `build_plot_title`)
                drawn in the top-right corner; omitted if None.
        """
        ndim = X_new.shape[1]
        base_height = 4
        tag_height = 0.4  # extra headroom reserved for `title`, kept out of the plot itself
        fig, ax = plt.subplots(figsize=(6, base_height + tag_height if title else base_height))

        if isinstance(geom, dde.geometry.GeometryXTime):
            xmin, xmax = geom.geometry.bbox
            tmin, tmax = geom.timedomain.t0, geom.timedomain.t1
            ax.add_patch(plt.Rectangle(
                (xmin[0], tmin), xmax[0] - xmin[0], tmax - tmin,
                fill=False, edgecolor="black", linewidth=1, linestyle="--", label="domain"
            ))
            ax.set_xlim(xmin[0], xmax[0])
            ax.set_ylim(tmin, tmax)
        else:
            bmin, bmax = geom.bbox
            if ndim == 1:
                ax.axvspan(bmin[0], bmax[0], color="black", alpha=0.05, label="domain")
                ax.set_xlim(bmin[0], bmax[0])
            else:
                ax.add_patch(plt.Rectangle(
                    (bmin[0], bmin[1]), bmax[0] - bmin[0], bmax[1] - bmin[1],
                    fill=False, edgecolor="black", linewidth=1, linestyle="--", label="domain"
                ))
                ax.set_xlim(bmin[0], bmax[0])
                ax.set_ylim(bmin[1], bmax[1])

        if X_old is not None and len(X_old) > 0:
            if ndim == 1:
                ax.scatter(X_old[:, 0], np.zeros(len(X_old)), s=1, c="lightgray", label="previous points")
            else:
                ax.scatter(X_old[:, 0], X_old[:, 1], s=1, c="lightgray", label="previous points")

        if ndim == 1:
            ax.scatter(X_new[:, 0], np.zeros(len(X_new)), s=1, c="red", label="new points")
            ax.set_xlabel("x")
            ax.set_yticks([])
        else:
            ax.scatter(X_new[:, 0], X_new[:, 1], s=1, c="red", label="new points")
            ax.set_xlabel("x")
            ax.set_ylabel("t" if isinstance(geom, dde.geometry.GeometryXTime) else "y")

        plot_title = "RAR — points added" + (f" at epoch {iter}" if iter is not None else "")
        ax.set_title(plot_title)
        ax.legend(loc="upper right")
        plt.tight_layout(rect=(0, 0, 1, 0.90) if title else (0, 0, 1, 1))

        if title:
            fig.text(0.99, 0.97, title, ha="right", va="top", fontsize=10, color="dimgray")

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            stem = fname if fname is not None else f"rar_epoch_{iter}"
            plt.savefig(os.path.join(save_dir, f"{stem}.png"), dpi=300)
        plt.close()
