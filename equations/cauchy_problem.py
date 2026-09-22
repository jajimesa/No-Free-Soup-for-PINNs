from abc import ABC, abstractmethod
import libraries.deepxde as dde


class CauchyProblem(ABC):
    """
    Interface for Cauchy problems (initial value or contour problems).
    Notation: X = (x, t) for evolutionary problems.
    """

    def __init__(
        self,
        num_domain: int,
        num_boundary: int,
        num_test: int,
        train_distribution: str = "LHS",
        num_initial: int = None,
        ref_path: str = None,
    ):
        """
        Args:
            num_domain: Number of collocation points sampled in the domain
                interior.
            num_boundary: Number of points sampled on the boundary.
            num_test: Number of points used for testing.
            train_distribution: Sampling distribution for the training points.
            num_initial: Number of initial-condition points; only applies to
                evolutionary problems (`dde.data.TimePDE`), leave as `None`
                for stationary problems built on `dde.data.PDE`.
            ref_path: Default path to read the reference solution from;
                concrete subclasses should hardcode their own default (e.g.
                Burgers' `equations/solutions/Burgers.npz`) so callers only need to
                pass a different one to switch reference solutions.
        """
        self.num_domain = num_domain
        self.num_boundary = num_boundary
        self.num_test = num_test
        self.train_distribution = train_distribution
        self.num_initial = num_initial
        self.ref_path = ref_path


    @abstractmethod
    def pde_residual(self, X, u):
        """
        Evaluates a PDE operator.

        Args:
            X: Input data (points).
            u: Network output at those points.

        Returns:
            The PDE residual at each point in X.
        """


    @abstractmethod
    def boundary_residual(self, X, u):
        """
        Evaluates the boundary operator B[u], restricted to points on the
        boundary. Usable as a `dde.Model.predict(..., operator=...)`
        operator.

        Args:
            X: Input data (points on the boundary).
            u: Network output at those points.

        Returns:
            The boundary residual at each point in X.
        """


    def eval_boundary_points(self, geom, num_bc, random="LHS"):
        """
        Samples boundary points for the physics score's BC term.

        Defaults to the geometry's boundary sampler; problems whose BC is
        not pointwise (e.g. periodic) override this to encode the pairing
        their `boundary_residual` expects.

        Args:
            geom: Domain geometry to sample from.
            num_bc: Number of boundary points to sample.
            random: Sampling distribution.

        Returns:
            An (M, d) array of boundary points.
        """
        return geom.random_boundary_points(num_bc, random=random)


    def apply_constraints(self, net):
        """
        Attaches hard-constraint output transforms to `net`, returning it.

        No-op by default (soft-constraint problems enforce IC/BC as loss
        terms); hard-constraint subclasses override this to reparametrise
        the network output so the conditions hold exactly by construction.

        Args:
            net: Network to (optionally) wrap with an output transform.

        Returns:
            The same `net`, with any hard constraints attached.
        """
        return net


    def embed_features(self, X):
        """
        Maps raw domain points to the network's actual input space.

        Identity by default. Hard-constraint problems that attach a fixed,
        parameter-free input feature transform (e.g. Fourier features for
        periodicity) override this to apply the same map, so callers that
        must feed the *bare* network can hand it inputs of the right
        dimensionality.

        Args:
            X: Raw domain points, shape (N, d_in) (numpy array or torch
                tensor).

        Returns:
            The embedded points; the same `X` unchanged by default, shape
            (N, d_embed) for problems with a feature transform.
        """
        return X


    def initial_residual(self, u, u_ref):
        """
        Evaluates the initial-condition error (only meaningful for
        evolutionary problems).

        Args:
            u: Network output at the initial points.
            u_ref: Reference solution at the initial points.

        Returns:
            The difference u - u_ref.
        """
        return u - u_ref


    @abstractmethod
    def ref_data(self):
        """
        Loads the reference solution.

        Returns:
            A tuple (X, u): input data and the corresponding reference
            solution values.
        """


    @abstractmethod
    def pde_data(self) -> dde.data.pde:
        """
        Builds the Cauchy problem's data object.

        Returns:
            A `TimePDE` or `PDE` instance, depending on whether the problem
            is evolutionary or stationary.
        """


    @property
    @abstractmethod
    def n_outputs(self) -> int:
        """
        Returns:
            Number of output components (1 for scalar PDEs, 2 for NLS-type
            systems).
        """


    @property
    @abstractmethod
    def output_names(self) -> list[str]:
        """
        Returns:
            Names of the output components, e.g. ['u'] or ['h', 'v'].
        """


    @property
    def is_complex(self) -> bool:
        """
        Returns:
            Whether the solution is complex-valued and predicted as its
            [real, imag] parts, which enables a |u| magnitude view.
        """
        return False


    @property
    def is_stationary(self) -> bool:
        """
        Returns:
            Whether the problem has no time dimension (built on
            `dde.data.PDE` rather than `TimePDE`), so it carries no initial
            condition. Evolutionary problems (the default) return False.
        """
        return False


    @property
    def axis_labels(self) -> tuple[str, str]:
        """
        Returns:
            Labels for the two input columns [col 0, col 1] when plotting;
            ('x', 't') for evolutionary problems (the default), overridden
            e.g. to ('x', 'y') for stationary 2D problems.
        """
        return ("x", "t")


class CauchyProblemHC(CauchyProblem):
    """
    Hard-constraint Cauchy problems. Initial and boundary conditions are 
    satisfied *exactly by construction* via a network output transform 
                    u = g0(x) + φ(x, t)·N(x, t), 
    instead of softly as extra loss terms. The only training loss left 
    is then the PDE residual, so `pde_data()` carries no IC/BC and samples 
    no boundary/initial points.
    """

    @abstractmethod
    def output_transform(self, x, y):
        """
        Reparametrises the raw network output so IC/BC hold exactly.

        Args:
            x: Input points (columns [x, t]), as passed by DeepXDE.
            y: Raw network output at those points.

        Returns:
            The constrained output u(x, t).
        """


    def apply_constraints(self, net):
        """
        Attaches the hard-constraint output transform to `net`.

        Args:
            net: Network to wrap with the output transform.

        Returns:
            The same `net`, now enforcing the IC/BC exactly.
        """
        net.apply_output_transform(self.output_transform)
        return net


    def pde_data(self) -> dde.data.TimePDE:
        """
        Builds the data object with the PDE residual as the only loss:
        no IC/BC terms and no boundary/initial points, since those are
        enforced by the output transform instead.

        Returns:
            A `TimePDE` over the problem's space-time geometry.
        """
        geom = dde.geometry.Interval(self.x_min, self.x_max)
        timedomain = dde.geometry.TimeDomain(self.t_min, self.t_max)
        geomtime = dde.geometry.GeometryXTime(geom, timedomain)

        return dde.data.TimePDE(
            geomtime,
            self.pde_residual,
            [],
            num_domain=self.num_domain,
            num_boundary=0,
            num_initial=0,
            train_distribution=self.train_distribution,
            num_test=self.num_test,
        )