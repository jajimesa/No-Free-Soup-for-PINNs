#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export DDE_BACKEND="pytorch"

PY="${PYTHON:-python}"

ALL_REGIMES=(independent early late)
INGREDIENTS_SCRIPT="pipeline/training/ingredients.py"
RANKING_SCRIPT="pipeline/training/ranking.py"
QUALITY_SCRIPT="pipeline/training/quality.py"

REGIMES_CSV=""
PROBLEMS_CSV=""
ARCHS_CSV=""
EXCLUDE_CSV=""

job_banner() {
    local regime="$1" problem="$2" arch="$3" script="$4"
    printf '\xe2\x96\xb6 %s  %s/%s  \xe2\x86\x92  %s\n' "$regime" "$problem" "$arch" "$script"
}

usage() {
    cat <<'USAGE'
Usage: report_training.sh [--regime R[,R...]] [--problem P[,P...]] [--arch A[,A...]]
                          [--exclude P[,P...]]

  --regime   independent, early, late               (default: all three)
  --problem  problem keys, e.g. heat, burgers_hc    (default: every problem)
  --arch     narrow, standard, wide,                 (default: every valid
             overparametrised, or an arch key         arch for each selected
             such as A1                               problem)
  --exclude  problem keys to drop from the sweep    (default: none)

Each flag accepts a single value or a comma-separated list; repeating a
flag accumulates values. --exclude is applied after --problem.

Rebuilds outputs/ingredients/ingredients.csv and outputs/ingredients/ranking.csv
from the verdicts training left in each attempt's config.json, then
outputs/ingredients/quality.csv (median/IQR of l2_lbfgs, pooled across every
training regime) from ingredients.csv. No training and no model loads, so it
is safe to re-run at any time; run pipeline/training/run_training.sh first for
any (regime, problem, arch) triple that has not been trained yet.
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --regime)  REGIMES_CSV="${REGIMES_CSV:+$REGIMES_CSV,}$2";    shift 2 ;;
        --problem) PROBLEMS_CSV="${PROBLEMS_CSV:+$PROBLEMS_CSV,}$2"; shift 2 ;;
        --arch)    ARCHS_CSV="${ARCHS_CSV:+$ARCHS_CSV,}$2";          shift 2 ;;
        --exclude) EXCLUDE_CSV="${EXCLUDE_CSV:+$EXCLUDE_CSV,}$2";    shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

if [[ -n "$REGIMES_CSV" ]]; then
    IFS=',' read -ra WANTED_REGIMES <<< "$REGIMES_CSV"
    for r in "${WANTED_REGIMES[@]}"; do
        known=""
        for k in "${ALL_REGIMES[@]}"; do [[ "$r" == "$k" ]] && known=1; done
        [[ -z "$known" ]] && { echo "Unknown regime '$r'; known ones are ${ALL_REGIMES[*]}." >&2; exit 1; }
    done
    REGIMES=()
    for k in "${ALL_REGIMES[@]}"; do
        for r in "${WANTED_REGIMES[@]}"; do [[ "$r" == "$k" ]] && REGIMES+=("$k"); done
    done
else
    REGIMES=("${ALL_REGIMES[@]}")
fi

enumerate_pairs() {
    PINN_PROBLEMS_FILTER="$1" PINN_ARCHS_FILTER="$2" PINN_EXCLUDE_FILTER="$3" "$PY" - <<'EOF'
import os
from configuration.architectures import ARCHITECTURES, ARCH_SIZES, PROBLEM_ARCHS

problems_filter = os.environ.get("PINN_PROBLEMS_FILTER", "")
archs_filter = os.environ.get("PINN_ARCHS_FILTER", "")
exclude_filter = os.environ.get("PINN_EXCLUDE_FILTER", "")

problems = problems_filter.split(",") if problems_filter else list(PROBLEM_ARCHS)
archs_wanted = archs_filter.split(",") if archs_filter else None
excluded = set(exclude_filter.split(",")) if exclude_filter else set()

for problem in excluded:
    if problem not in PROBLEM_ARCHS:
        raise SystemExit(f"Unknown problem '{problem}' in --exclude; known ones are {list(PROBLEM_ARCHS)}.")

for problem in problems:
    if problem not in PROBLEM_ARCHS:
        raise SystemExit(f"Unknown problem '{problem}'; known ones are {list(PROBLEM_ARCHS)}.")
    if problem in excluded:
        continue

    if archs_wanted is None:
        selected = list(PROBLEM_ARCHS[problem])
    else:
        # A size name indexes into whichever architecture family this problem
        # uses; a raw arch key just filters, so both spellings mix in one sweep.
        selected = []
        for token in archs_wanted:
            if token in ARCH_SIZES:
                arch = PROBLEM_ARCHS[problem][ARCH_SIZES.index(token)]
                if arch not in selected:
                    selected.append(arch)
            elif token in ARCHITECTURES:
                if token in PROBLEM_ARCHS[problem] and token not in selected:
                    selected.append(token)
            else:
                raise SystemExit(
                    f"Unknown arch '{token}'; use a size name {list(ARCH_SIZES)} "
                    f"or an arch key from {list(ARCHITECTURES)}."
                )

    for arch in selected:
        print(f"{problem} {arch}")
EOF
}

echo "REGIMES  = ${REGIMES[*]}"
echo "PROBLEMS = ${PROBLEMS_CSV:-<all>}"
echo "ARCHS    = ${ARCHS_CSV:-<all valid per problem>}"
echo "EXCLUDE  = ${EXCLUDE_CSV:-<none>}"

# Assigned first rather than piped straight into mapfile, so a failure inside
# enumerate_pairs aborts here instead of looking like an empty sweep.
PAIRS_RAW=$(enumerate_pairs "$PROBLEMS_CSV" "$ARCHS_CSV" "$EXCLUDE_CSV" | tr -d '\r')

if [[ -z "$PAIRS_RAW" ]]; then
    echo "No (problem, arch) pairs matched the given --problem/--arch/--exclude filters." >&2
    exit 1
fi

mapfile -t PAIRS <<< "$PAIRS_RAW"
n=${#PAIRS[@]}

# Regime outer, (problem, arch) inner
for regime in "${REGIMES[@]}"; do
    for pair in "${PAIRS[@]}"; do
        read -r problem arch <<< "$pair"
        echo
        job_banner "$regime" "$problem" "$arch" "$INGREDIENTS_SCRIPT"
        PINN_TRAINING_REGIME="$regime" PINN_PROBLEM="$problem" PINN_ARCH="$arch" \
            "$PY" "$INGREDIENTS_SCRIPT"
        job_banner "$regime" "$problem" "$arch" "$RANKING_SCRIPT"
        PINN_TRAINING_REGIME="$regime" PINN_PROBLEM="$problem" PINN_ARCH="$arch" \
            "$PY" "$RANKING_SCRIPT"
    done
done

echo
echo "Done: ingredients+ranking sweep finished ($n problem/arch pair(s) x ${#REGIMES[@]} regime(s))."

echo
echo "Aggregating quality.csv..."
for pair in "${PAIRS[@]}"; do
    read -r problem arch <<< "$pair"
    echo
    printf '\xe2\x96\xb6 %s/%s  \xe2\x86\x92  %s\n' "$problem" "$arch" "$QUALITY_SCRIPT"
    PINN_PROBLEM="$problem" PINN_ARCH="$arch" "$PY" "$QUALITY_SCRIPT"
done

echo
echo "Done: quality sweep finished ($n problem/arch pair(s))."
