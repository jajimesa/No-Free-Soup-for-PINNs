from configuration import regimes

GLOBAL_RNG_SEED = 0   # dde.config.set_random_seed(GLOBAL_RNG_SEED), called by every script using deepxde

# Held-out grids
RANKING_SEED    = 1
TASTING_SEED    = 2
GREEDY_SEED     = 3
ACTIVATION_SEED = 4

# Aligning
WM_SEED = 5   # weight-matching coordinate descent: layer visiting order, sign-pattern restarts

# Admission
CERTIFICATION_SEED = 6   # X_certification: certifies each replica during training

# Ingredient seed blocks: disjoint by construction, no registry needed.
#     seed(training_regime, ingredient, attempt) = TRAINING_REGIME_SEED_OFFSET[training_regime]
#                                                  + SEED_BASE + ingredient * SEED_STRIDE + attempt
N_CHILDREN   = 8
SEED_BASE    = 1_000
SEED_STRIDE  = 100
MAX_ATTEMPTS = 10
TRAINING_REGIME_SEED_OFFSET =   {
                                    regimes.TRAINING_REGIME_INDEPENDENT: 0,
                                    regimes.TRAINING_REGIME_EARLY:       10_000,
                                    regimes.TRAINING_REGIME_LATE:        20_000
                                }

# Parent seed block: neutral across training regimes, one shared trajectory for early/late.
#     parent_seed(attempt) = PARENT_SEED_BASE + attempt
PARENT_SEED_BASE = 900


def ingredient_seed(training_regime: str, ingredient: int, attempt: int) -> int:
    """
    Deterministic candidate seed for one (training_regime, ingredient, attempt):

        seed = TRAINING_REGIME_SEED_OFFSET[training_regime] + SEED_BASE
             + ingredient * SEED_STRIDE + attempt

    Args:
        training_regime: "independent", "early" or "late".
        ingredient: Ingredient index, 0..N_CHILDREN-1.
        attempt: Attempt index, 0..MAX_ATTEMPTS-1.

    Returns:
        The seed for this attempt.
    """
    return TRAINING_REGIME_SEED_OFFSET[training_regime] + SEED_BASE + ingredient * SEED_STRIDE + attempt


def parent_seed(attempt: int) -> int:
    """
    Deterministic candidate seed for one parent attempt:

        seed = PARENT_SEED_BASE + attempt

    Args:
        attempt: Attempt index, 0..MAX_ATTEMPTS-1.

    Returns:
        The seed for this attempt.
    """
    return PARENT_SEED_BASE + attempt


