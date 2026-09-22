from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from configuration.hyperparameters import DATA_FIDELITY_TOLERANCE

if TYPE_CHECKING:
    from .cauchy_problem import CauchyProblem


class CauchyCertificate(ABC):
    """
    Admission criterion for one trained replica of a CauchyProblem.
    """

    def __init__(self, problem: CauchyProblem):
        self.problem = problem


    def data_violations(self, model, points) -> dict:
        """
        Relative violations of the analytically known IC/BC, dimensionless
        so one tolerance applies across the whole suite:
    
            ic_violation = ||u(X_ic) - u_ic||_L2 / ||u_ic||_L2
            bc_violation = ||boundary_residual(X_bc, u(X_bc))||_L2 / U
    
        with U = ||u_ic||_oo.
    
        Args:
            model: A `dde.Model` (or anything exposing `.predict`).
            points: The (X_pde, X_bc, X_ic, u_ic) tuple of a physics grid,
                with the blocks the problem carries no term for left as None.
    
        Returns:
            A dict with `ic_violation`, `bc_violation` (None where the
            problem carries no such term, or where it's hard-constraint).
        """
        from .cauchy_problem import CauchyProblemHC
        from utilities.evaluation import l2_norm, linfinity_norm
    
        if isinstance(self.problem, CauchyProblemHC):
            return {"ic_violation": None, "bc_violation": None}
    
        X_pde, X_bc, X_ic, u_ic = points
    
        ic_violation = None
        if X_ic is not None:
            u_pred = model.predict(X_ic)
            ic_violation = l2_norm(u_pred - u_ic) / l2_norm(u_ic)
    
        bc_violation = None
        if X_bc is not None:
            U = linfinity_norm(u_ic) if u_ic is not None else linfinity_norm(model.predict(X_pde))
            residual = model.predict(X_bc, operator=self.problem.boundary_residual)
            bc_violation = l2_norm(residual) / U
    
        return {"ic_violation": ic_violation, "bc_violation": bc_violation}


    def measure(self, model, points) -> dict:
        """
        Every violation this certificate checks, in one dict.

        Args:
            model: A `dde.Model` built from the replica's weights.
            points: The (X_pde, X_bc, X_ic, u_ic) tuple of a physics grid.

        Returns:
            `data_violations` merged with `structural_violations`.
        """
        return self.data_violations(model, points) | self.structural_violations(model)


    def verdict(self, measurements: dict, finished: bool) -> dict:
        """
        Admission decision for one trained replica:

            accepted <=> finished and max{ measurements[k] : k ends in
                         "_violation", measurements[k] is not None }
                         <= DATA_FIDELITY_TOLERANCE

        An empty maximum (every violation None, as in hard-constraint
        problems) accepts, so a finite run is the only requirement there.

        Args:
            measurements: As returned by `measure`.
            finished: Whether training ran to completion, i.e. no phase
                stopped on a non-finite loss.

        Returns:
            A dict with `accepted` and `reason` -- "nonfinite" when
            `finished` is False, the first offending key when a violation
            exceeds the tolerance, None when accepted.
        """
        if not finished:
            return {"accepted": False, "reason": "nonfinite"}

        for name, violation in measurements.items():
            if not name.endswith("_violation") or violation is None:
                continue
            if violation > DATA_FIDELITY_TOLERANCE:
                return {"accepted": False, "reason": name}

        return {"accepted": True, "reason": None}


    @abstractmethod
    def structural_violations(self, model) -> dict:
        """
        Equation-specific structural invariants (symmetries, conserved
        quantities, invariant regions, ...), keyed by check name. Every
        key must end in "_violation" and be a dimensionless relative
        magnitude comparable with DATA_FIDELITY_TOLERANCE.

        Args:
            model: A `dde.Model` built from the replica's weights.

        Returns:
            Dict mapping each check name (ending in "_violation") to its
            measured violation.
        """    


class BurgersCertificate(CauchyCertificate):

    def structural_violations(self, model) -> dict:
        return {}


class HeatCertificate(CauchyCertificate):

    def structural_violations(self, model) -> dict:
        return {}


class AllenCahnCertificate(CauchyCertificate):

    def structural_violations(self, model) -> dict:
        return {}


class ConvectionCertificate(CauchyCertificate):

    def structural_violations(self, model) -> dict:
        return {}


class HelmholtzCertificate(CauchyCertificate):

    def structural_violations(self, model) -> dict:
        return {}


class SchrodingerNLCertificate(CauchyCertificate):

    def structural_violations(self, model) -> dict:
        return {}


CERTIFICATES = {
    "burgers"    : BurgersCertificate,       "burgers_hc"    : BurgersCertificate,
    "heat"       : HeatCertificate,          "heat_hc"       : HeatCertificate,
    "allen_cahn" : AllenCahnCertificate,     "allen_cahn_hc" : AllenCahnCertificate,
    "convection" : ConvectionCertificate,    "convection_hc" : ConvectionCertificate,
    "helmholtz"  : HelmholtzCertificate,     "helmholtz_hc"  : HelmholtzCertificate,
    "schrodinger": SchrodingerNLCertificate, "schrodinger_hc": SchrodingerNLCertificate,
}
