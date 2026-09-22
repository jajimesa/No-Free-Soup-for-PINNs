#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export DDE_BACKEND="pytorch"

PY="${PYTHON:-python}"

ALL_REGIMES=(independent early late)
ALL_STAGES=(ensemble naive git_rebasin sign_rebasin)
declare -A STAGE_SCRIPT=(
    [ensemble]="pipeline/cooking/ensemble.py"
    [naive]="pipeline/cooking/naive.py"
    [git_rebasin]="pipeline/cooking/git_rebasin.py"
    [sign_rebasin]="pipeline/cooking/sign_rebasin.py"
)

STAGES_CSV=""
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
Usage: run_averaging.sh [--stage S[,S...]] [--regime R[,R...]] [--problem P[,P...]] [--arch A[,A...]]

  --stage    ensemble, naive, git_rebasin,          (default: all four)
             sign_rebasin
  --regime   independent, early, late               (default: all three)
  --problem  problem keys, e.g. heat, burgers_hc    (default: every problem)
  --arch     narrow, standard, wide,                (default: every valid
             overparametrised, or an arch key         arch for each selected
             such as A1; a size name resolves          problem)
             to whichever family the problem
             uses, an arch key just filters
  --exclude  problem keys to drop from the sweep,    (default: none)
             e.g. allen_cahn

Each flag accepts a single value or a comma-separated list; repeating a
flag accumulates values. --exclude is applied after --problem.
Every stage reads outputs/ingredients/ranking.csv, so run
pipeline/selection/run_selection.sh first for any (regime, problem, arch)
triple that isn't ranked yet.
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage)   STAGES_CSV="${STAGES_CSV:+$STAGES_CSV,}$2";       shift 2 ;;
        --regime)  REGIMES_CSV="${REGIMES_CSV:+$REGIMES_CSV,}$2";    shift 2 ;;
        --problem) PROBLEMS_CSV="${PROBLEMS_CSV:+$PROBLEMS_CSV,}$2"; shift 2 ;;
        --arch)    ARCHS_CSV="${ARCHS_CSV:+$ARCHS_CSV,}$2";          shift 2 ;;
        --exclude) EXCLUDE_CSV="${EXCLUDE_CSV:+$EXCLUDE_CSV,}$2";    shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

if [[ -n "$STAGES_CSV" ]]; then
    IFS=',' read -ra WANTED_STAGES <<< "$STAGES_CSV"
    for s in "${WANTED_STAGES[@]}"; do
        known=""
        for k in "${ALL_STAGES[@]}"; do [[ "$s" == "$k" ]] && known=1; done
        [[ -z "$known" ]] && { echo "Unknown stage '$s'; known ones are ${ALL_STAGES[*]}." >&2; exit 1; }
    done
    STAGES=()
    for k in "${ALL_STAGES[@]}"; do
        for s in "${WANTED_STAGES[@]}"; do [[ "$s" == "$k" ]] && STAGES+=("$k"); done
    done
else
    STAGES=("${ALL_STAGES[@]}")
fi

if [[ -n "$REGIMES_CSV" ]]; then
    IFS=',' read -ra REGIMES <<< "$REGIMES_CSV"
    for r in "${REGIMES[@]}"; do
        known=""
        for k in "${ALL_REGIMES[@]}"; do [[ "$r" == "$k" ]] && known=1; done
        [[ -z "$known" ]] && { echo "Unknown regime '$r'; known ones are ${ALL_REGIMES[*]}." >&2; exit 1; }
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
        # A size name indexes into whichever family the problem
        # uses, a raw arch key just filters, so both spellings mix in one sweep.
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

echo "STAGES   = ${STAGES[*]}"
echo "REGIMES  = ${REGIMES[*]}"
echo "PROBLEMS = ${PROBLEMS_CSV:-<all>}"
echo "ARCHS    = ${ARCHS_CSV:-<all valid per problem>}"
echo "EXCLUDE  = ${EXCLUDE_CSV:-<none>}"

mapfile -t PAIRS < <(enumerate_pairs "$PROBLEMS_CSV" "$ARCHS_CSV" "$EXCLUDE_CSV" | tr -d '\r')
n=${#PAIRS[@]}

# Regime outer, (problem, arch) inner
for regime in "${REGIMES[@]}"; do
    for pair in "${PAIRS[@]}"; do
        read -r problem arch <<< "$pair"
        for stage in "${STAGES[@]}"; do
            script="${STAGE_SCRIPT[$stage]}"
            echo
            job_banner "$regime" "$problem" "$arch" "$script"
            PINN_TRAINING_REGIME="$regime" PINN_PROBLEM="$problem" PINN_ARCH="$arch" "$PY" "$script"
        done
    done
done

if [[ "$n" -eq 0 ]]; then
    echo "No (problem, arch) pairs matched the given --problem/--arch/--exclude filters." >&2
    exit 1
fi

echo "Done: averaging sweep finished ($n problem/arch pair(s) x ${#REGIMES[@]} regime(s) x ${#STAGES[@]} stage(s))."
