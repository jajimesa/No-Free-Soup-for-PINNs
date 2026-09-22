import warnings

import numpy as np

from utilities.persistence import load_ingredients, QualityCSV
from utilities.entrypoint import env_str, validate_run_params
from configuration import regimes


#####################################################
PROBLEM = "burgers"
ARCH    = "A2"
#####################################################

PROBLEM = env_str("PINN_PROBLEM", PROBLEM)
ARCH    = env_str("PINN_ARCH", ARCH)

validate_run_params(PROBLEM, ARCH)


# Building a quality summary from the ingredients
rows = []
per_regime = {}
for training_regime in regimes.TRAINING_REGIME_ORDER:
    regime_rows = load_ingredients(training_regime, PROBLEM, ARCH)
    per_regime[training_regime] = len(regime_rows)
    rows.extend(regime_rows)

if not rows:
    warnings.warn(f"[QUALITY] {PROBLEM}/{ARCH}: no ingredients recorded yet; nothing to aggregate.")
else:
    l2_values = [row["l2_lbfgs"] for row in rows if row["l2_lbfgs"] is not None]

    if l2_values:
        l2_median = float(np.median(l2_values))
        l2_q1 = float(np.percentile(l2_values, 25))
        l2_q3 = float(np.percentile(l2_values, 75))
    else:
        l2_median = l2_q1 = l2_q3 = ""

    quality_row = {
        "problem": PROBLEM, "arch": ARCH,
        "n_ingredients": len(rows), "n_scored": len(l2_values),
        "l2_median": l2_median, "l2_q1": l2_q1, "l2_q3": l2_q3,
    }
    QualityCSV().save_all([quality_row], PROBLEM, ARCH)

    per_regime_str = ", ".join(f"{regime}={n}" for regime, n in per_regime.items())
    print(f"[QUALITY] {PROBLEM}/{ARCH} -> {len(rows)} ingredients ({per_regime_str}), "
          f"{len(l2_values)} scored:")
    if l2_values:
        print(f"  l2_lbfgs median={l2_median:.4e}  IQR=[{l2_q1:.4e}, {l2_q3:.4e}]")
