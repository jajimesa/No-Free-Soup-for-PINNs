
FLOAT64 = True   # network dtype for both training and checkpoint reload

ACTIVATION  = "tanh"
INITIALISER = "Glorot normal"

LR_BASE  = 1e-3
RHO_GRID = (1/10, 1/7, 1/5, 1/4, 3/8, 1/2, 3/4, 1)

NUM_PDE_TRAINING = 5_000
NUM_BC_TRAINING  = 400
NUM_IC_TRAINING  = 400
NUM_TEST         = 5_000

SAMPLING_DISTRIBUTION = "LHS"

RAR_PERIOD  = 4_000
RAR_SAMPLES = 3_000
RAR_PLOT = True

ADAM_ITERATIONS  = 20_000
LBFGS_ITERATIONS = 15_000

NUM_PDE_RANKING = 5_000    # X_ranking: ranks the ingredients
NUM_BC_RANKING  = 400
NUM_IC_RANKING  = 400

NUM_PDE_GREEDY = 5_000   # X_greedy: scores greedy-soup accept/reject decisions
NUM_BC_GREEDY  = 400
NUM_IC_GREEDY  = 400

NUM_PDE_TASTING = 5_000   # X_tasting: reports the quality of the soups
NUM_BC_TASTING  = 400
NUM_IC_TASTING  = 400

NUM_PDE_CERTIFICATION = 5_000   # X_certification: checks the ingredient physical quality
NUM_BC_CERTIFICATION  = 400
NUM_IC_CERTIFICATION  = 400

NUM_PDE_ACTIVATION    = 1_600   # X_activation: points for activation matching
NUM_BC_ACTIVATION     = 200
NUM_IC_ACTIVATION     = 200
BATCH_SIZE_ACTIVATION = 200     # points per batch when comparing activations

EARLY_BRANCH_ITERATION = 10_000
LATE_BRANCH_ITERATION  = 15_000

DATA_FIDELITY_TOLERANCE = 0.1   # provisional