# Soup regimes.
SOUP_REGIME_ENSEMBLE    = "ensemble"    # (Not an actual soup)
SOUP_REGIME_NAIVE       = "naive"
SOUP_REGIME_GITREBASIN  = "git_rebasin"
SOUP_REGIME_SIGNREBASIN = "sign_rebasin"

# Matching types.
WEIGHT_MATCHING     = "weight"
ACTIVATION_MATCHING = "activation"

MATCHING_TYPE_ORDER = (WEIGHT_MATCHING, ACTIVATION_MATCHING)
MATCHING_TYPES      = set(MATCHING_TYPE_ORDER)


# Soup types.
SOUP_TYPE_UNIFORM = "uniform"
SOUP_TYPE_GREEDY  = "greedy"

SOUP_REGIME_ORDER = (
    SOUP_REGIME_ENSEMBLE, 
    SOUP_REGIME_NAIVE, 
    SOUP_REGIME_GITREBASIN, 
    SOUP_REGIME_SIGNREBASIN,
)
SOUP_TYPE_ORDER         = (SOUP_TYPE_UNIFORM, SOUP_TYPE_GREEDY)

SOUP_REGIMES     = set(SOUP_REGIME_ORDER)
SOUP_TYPES       = set(SOUP_TYPE_ORDER)

# Ranking.
RANKING_CRITERION_PHYSICS = "score"
RANKING_CRITERION_L2      = "l2"

RANKING_CRITERION_ORDER = (RANKING_CRITERION_PHYSICS, RANKING_CRITERION_L2)

# Training regimes.
TRAINING_REGIME_INDEPENDENT = "independent"
TRAINING_REGIME_EARLY       = "early"
TRAINING_REGIME_LATE        = "late"

# Canonical pipeline ordering of the tokens above.
TRAINING_REGIME_ORDER = (TRAINING_REGIME_INDEPENDENT, TRAINING_REGIME_EARLY, TRAINING_REGIME_LATE)
TRAINING_REGIMES      = set(TRAINING_REGIME_ORDER)

def check_training_regime(training_regime):
    if training_regime not in TRAINING_REGIMES:
        raise ValueError(f"Unknown training_regime '{training_regime}'; known ones are {sorted(TRAINING_REGIMES)}.")

def check_soup_regime(soup_regime):
    if soup_regime not in SOUP_REGIMES:
        raise ValueError(f"Unknown soup_regime '{soup_regime}'; known ones are {sorted(SOUP_REGIMES)}.")

def check_soup_type(soup_type):
    if soup_type not in SOUP_TYPES:
        raise ValueError(f"Unknown soup_type '{soup_type}'; known ones are {sorted(SOUP_TYPES)}.")

def check_matching_type(matching_type):
    if matching_type not in MATCHING_TYPES:
        raise ValueError(
            f"Unknown matching type '{matching_type}'; known ones are {sorted(MATCHING_TYPES)}."
        )
