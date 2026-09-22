import libraries.deepxde as dde

from equations.cauchy_problem import CauchyProblem
from utilities.persistence import build_model
from utilities.evaluation import physics_score, l2_relative_error
from configuration import regimes


class PredictionEnsemble:
    """
    Prediction ensemble: combines the *predictions* of N models as
    sum_i w_i * u_i(x). The output-space counterpart of a soup (which
    combines weights), used as its natural baseline. With w_i = 1/N it
    is the uniform ensemble, the baseline for the uniform soup.

    Exposes the same `predict` interface as `dde.Model`, so it can be
    passed anywhere a model is only used for prediction.
    """

    def __init__(self, models: list, weights: list = None):
        """
        Args:
            models: Ensemble members.
            weights: One weight per model; None for uniform (w_i = 1/N).
                Used as given -- they are NOT normalized, so pass weights
                summing to 1 for a convex combination.
        """
        if not models:
            raise ValueError("PredictionEnsemble needs at least one model")
        if weights is None:
            weights = [1.0 / len(models)] * len(models)
        if len(weights) != len(models):
            raise ValueError(
                f"Got {len(weights)} weights for {len(models)} models"
            )
        self.models = models
        self.weights = list(weights)


    def predict(self, X, operator=None):
        """
        Combines the members' predictions at `X` with weights w_i.

        Args:
            X: Input points.
            operator: Optional operator forwarded to each member's
                `predict`. Note the result is the *weighted combination
                of the operator outputs*, which only equals the operator
                of the combined prediction for linear operators (not,
                e.g., for nonlinear PDE residuals).

        Returns:
            The weighted combination of the members' outputs. For a
            vector-valued operator that returns a list of residuals (e.g. the
            multi-component PDE residual of a complex problem), the members are
            combined componentwise and the list structure is preserved.
        """
        preds = [model.predict(X, operator=operator) for model in self.models]
        if isinstance(preds[0], (list, tuple)):
            return [
                sum(w * p[k] for w, p in zip(self.weights, preds))
                for k in range(len(preds[0]))
            ]
        return sum(w * p for w, p in zip(self.weights, preds))


class SoupMaker:
    """
    Factory class for "model soups" (Wortsman et al., 2022): averages the weights of
    several networks (same architecture, trained independently) into a single set of
    weights, instead of ensembling their predictions.
    """

    def __init__(
        self,
        problem: CauchyProblem,
        layer_sizes: list,
        activation: str,
        initialiser: str,
    ):
        self.problem = problem
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.initialiser = initialiser


    def uniform_soup(self, state_dicts: list, compiled: bool = False) -> dde.Model:
        """
        Averages the given state dicts into a fresh model.

        Args:
            state_dicts: State dicts to average.
            compiled: Forwarded to `build_model`. If True, the returned
                model is compiled and ready for `.predict`.

        Returns:
            A `dde.Model` built from the averaged weights, compiled iff
            `compiled`.
        """

        num_models = len(state_dicts)

        # Averaging...
        averaged_state_dict = {}
        for key in state_dicts[0]:  # First state_dict as a reference point for the loop
            summed_param = state_dicts[0][key].clone()  # key = layer, value = tensor
            for state_dict in state_dicts[1:]:
                summed_param += state_dict[key]
            averaged_state_dict[key] = summed_param / num_models  # Average

        return build_model(
            self.problem, self.layer_sizes, self.activation, self.initialiser,
            averaged_state_dict, compiled=compiled,
        )


    def interpolate(self, state_dict_i: dict, state_dict_j: dict, alpha: float, compiled: bool = False) -> dde.Model:
        """
        Builds a fresh model from the linear interpolation of two state dicts:

            theta(alpha) = alpha * theta_i + (1 - alpha) * theta_j

        alpha=1 recovers state_dict_i exactly, alpha=0 recovers state_dict_j
        exactly -- the endpoints of a loss barrier sweep (see
        pipeline/experiments/loss_barrier.py).

        Args:
            state_dict_i, state_dict_j: The two state dicts to interpolate
                between; must share every key/shape (same architecture).
            alpha: Interpolation coefficient in [0, 1].
            compiled: Forwarded to `build_model`. If True, the returned
                model is compiled and ready for `.predict`.

        Returns:
            A `dde.Model` built from theta(alpha), compiled iff `compiled`.
        """
        interpolated_state_dict = {
            key: alpha * state_dict_i[key] + (1 - alpha) * state_dict_j[key]
            for key in state_dict_i
        }
        return build_model(
            self.problem, self.layer_sizes, self.activation, self.initialiser,
            interpolated_state_dict, compiled=compiled,
        )


    def greedy_soup(
        self, state_dicts: list, criterion: str, points: tuple = None, compiled: bool = False,
    ) -> tuple:
        """
        Greedily builds a soup: state dicts are added one at a time, in the
        given order, kept only if they do not worsen `criterion` on the
        running average.

        Args:
            state_dicts: Candidate state dicts, best candidate first (e.g.
                sorted by rank_physics/rank_l2, see pipeline/cooking/ranking.py).
            criterion: `fnames.CRITERION_PHYSICS` or `fnames.CRITERION_L2`
                (see `utilities.evaluation`).
            points: (X_pde, X_bc, X_ic, u_ic) physics grid; required iff
                `criterion` is `fnames.CRITERION_PHYSICS`. Ignored for
                `fnames.CRITERION_L2`, which scores against the problem's
                own reference solution instead.
            compiled: Forwarded to `build_model` for the final soup. If
                True, the returned model is compiled and ready for
                `.predict`.

        Returns:
            A tuple `(model, history)`: the `dde.Model` built from the
            accepted ingredients' average (compiled iff `compiled`), and
            the acceptance history, i.e, one record per candidate, in input
            order, with its criterion score and whether it was accepted.
        """
        if criterion == regimes.RANKING_CRITERION_PHYSICS and points is None:
            raise ValueError("points is required when criterion is CRITERION_PHYSICS")

        def score(sds):
            model = self.uniform_soup(sds, compiled=True)
            if criterion == regimes.RANKING_CRITERION_PHYSICS:
                return physics_score(self.problem, model, points)["physics_score"]
            if criterion == regimes.RANKING_CRITERION_L2:
                X_ref, u_ref = self.problem.ref_data()
                return l2_relative_error(u_ref, model.predict(X_ref))
            raise ValueError(f"Unknown criterion '{criterion}'")

        # The first candidate is always kept...
        ingredients = [state_dicts[0]]
        best_score = score(ingredients)
        history = [{"index": 0, "score": best_score, "accepted": True}]

        # Greedily walking the rest...
        for i, state_dict in enumerate(state_dicts[1:], start=1):
            candidate_score = score(ingredients + [state_dict])
            accepted = candidate_score <= best_score
            if accepted:
                ingredients.append(state_dict)
                best_score = candidate_score
            history.append({"index": i, "score": candidate_score, "accepted": accepted})

        return self.uniform_soup(ingredients, compiled=compiled), history


    def uniform_ensemble(
        self,
        state_dicts: list,
        uniform: bool = True,
        weights: list = None,
    ) -> PredictionEnsemble:
        """
        Builds a prediction ensemble from the given state dicts.
        
        Args:
            state_dicts: State dicts of the ensemble members.
            uniform: If True (default), use w_i = 1/N; `weights` must
                not be given. If False, `weights` is required.
            weights: One weight per state dict, used as given (not
                normalized); only when `uniform` is False.

        Returns:
            A `PredictionEnsemble` of already-compiled models, ready for
            `predict` (no further compilation needed).
        """
        if uniform and weights is not None:
            raise ValueError("weights must not be given when uniform=True")
        if not uniform and weights is None:
            raise ValueError("weights are required when uniform=False")

        models = []
        for state_dict in state_dicts:
            model = build_model(
                self.problem, self.layer_sizes, self.activation, self.initialiser,
                state_dict, compiled=True,
            )
            models.append(model)
        return PredictionEnsemble(models, weights=weights)


    def greedy_ensemble(self, state_dicts: list) -> tuple:
        """
        Greedily builds a prediction ensemble, keeping the ingredients only
        if they do not worsen the current L2 relative error.

        Args:
            state_dicts: Candidate state dicts, best candidate first (e.g.
                sorted by rank_physics/rank_l2, see pipeline/cooking/ranking.py).

        Returns:
            A tuple `(ensemble, history)`: the `PredictionEnsemble` built from
            the accepted ingredients, and the acceptance history.
        """
        X_ref, u_ref = self.problem.ref_data()

        def score(sds):
            return l2_relative_error(u_ref, self.uniform_ensemble(sds).predict(X_ref))

        # The first candidate is always kept...
        ingredients = [state_dicts[0]]
        best_score = score(ingredients)
        history = [{"index": 0, "score": best_score, "accepted": True}]

        # Greedily walking the rest...
        for i, state_dict in enumerate(state_dicts[1:], start=1):
            candidate_score = score(ingredients + [state_dict])
            accepted = candidate_score <= best_score
            if accepted:
                ingredients.append(state_dict)
                best_score = candidate_score
            history.append({"index": i, "score": candidate_score, "accepted": accepted})

        return self.uniform_ensemble(ingredients), history
