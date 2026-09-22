import os

from configuration.regimes import TRAINING_REGIMES
from configuration.architectures import PROBLEMS, PROBLEM_ARCHS


def env_str(name, default):
    """Returns env var `name` when set and non-empty, else `default`."""
    value = os.environ.get(name)
    return value if value else default


def env_bool(name, default):
    """Returns env var `name` parsed as a boolean flag when set, else `default`.

    Accepted truthy values (case-insensitive): "1", "true", "yes", "on".
    """
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def env_range(name, default):
    """Returns range(start, stop) from a "start:stop" env var, else `default`."""
    value = os.environ.get(name)
    if not value:
        return default
    start, stop = (int(x) for x in value.split(":"))
    return range(start, stop)


def env_list(name, default):
    """Returns a list from a comma-separated env var, else `default`."""
    value = os.environ.get(name)
    if not value:
        return default
    return value.split(",")


def validate_run_params(problem, arch, *, training_regime=None):
    """Validates that PROBLEM/ARCH, and optionally TRAINING_REGIME, are known to the project.

    Args:
        problem: Problem key, e.g. "burgers".
        arch: Architecture key, e.g. "A2".
        training_regime: Training regime key, e.g. "independent". Omit for scripts with no
            TRAINING_REGIME variable.

    Raises:
        ValueError: If any of the given values is not recognised.
    """
    if training_regime is not None and training_regime not in TRAINING_REGIMES:
        raise ValueError(
            f"Unknown training_regime '{training_regime}'; known ones are {list(TRAINING_REGIMES)}."
        )
    if problem not in PROBLEMS:
        raise ValueError(f"Unknown problem '{problem}'; known ones are {list(PROBLEMS)}.")
    if arch not in PROBLEM_ARCHS[problem]:
        raise ValueError(f"Architecture '{arch}' is not one of {PROBLEM_ARCHS[problem]} for '{problem}'.")


def validate_seeds_selected(seeds_selected, valid_seeds, *, training_regime=None):
    """Validates that seeds_selected is a subset of the project's valid seeds.

    Args:
        seeds_selected: Seeds chosen for this run.
        valid_seeds: Seeds the project defines for the relevant training regime.
        training_regime: Training regime name, used only to word the error message.

    Raises:
        ValueError: If seeds_selected is not a subset of valid_seeds.
    """
    if not set(seeds_selected) <= set(valid_seeds):
        scope = f"the '{training_regime}' regime's" if training_regime else "the project's"
        raise ValueError(
            f"seeds_selected {list(seeds_selected)} must be a subset of {scope} "
            f"seeds {list(valid_seeds)}."
        )
