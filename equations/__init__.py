"""
PDE problem definitions: the CauchyProblem base classes and every
implemented equation, re-exported for flat imports from the repo root
(configuration/architectures.py).

Lazy (PEP 562): eagerly importing every equation here would pull in
deepxde as a side effect of `import equations.certificates`, which
pipeline/selection/promote.py needs to stay free of -- see
equations/certificates.py's `decide`.
"""
_EXPORTS = {
    "CauchyProblem": ".cauchy_problem", "CauchyProblemHC": ".cauchy_problem",
    "AllenCahn": ".allen_cahn", "AllenCahnHC": ".allen_cahn",
    "Burgers": ".burgers", "BurgersHC": ".burgers",
    "Convection": ".convection", "ConvectionHC": ".convection",
    "Heat": ".heat", "HeatHC": ".heat",
    "Helmholtz": ".helmholtz", "HelmholtzHC": ".helmholtz",
    "SchrodingerNL": ".schrodinger", "SchrodingerNLHC": ".schrodinger",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    module = importlib.import_module(_EXPORTS[name], __name__)
    return getattr(module, name)
