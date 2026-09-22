#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export DDE_BACKEND="pytorch"

PY="${PYTHON:-python}"

ALL_REGIMES=(independent early late)
INDEPENDENT_SCRIPT="pipeline/training/independent.py"
PARENT_SCRIPT="pipeline/training/parent.py"
CHILD_SCRIPT="pipeline/training/child.py"

REGIMES_CSV=""
PROBLEMS_CSV=""
ARCHS_CSV=""
EXCLUDE_CSV=""
INGREDIENTS=""
GPU=""
PARENT_ONLY=0

job_banner() {
    local regime="$1" problem="$2" arch="$3" script="$4"
    printf '\xe2\x96\xb6 %s  %s/%s  \xe2\x86\x92  %s\n' "$regime" "$problem" "$arch" "$script"
}

usage() {
    cat <<'USAGE'
Usage: run_training.sh [--regime R[,R...]] [--problem P[,P...]] [--arch A[,A...]]
                       [--exclude P[,P...]] [--ingredients start:stop] [--gpu N]
                       [--parent-only]

  --regime       independent, early, late            (default: all three)
  --problem      problem keys, e.g. heat, burgers_hc (default: every problem)
  --arch         narrow, standard, wide,              (default: every valid
                 overparametrised, or an arch key      arch for each selected
                 such as A1; a size name resolves      problem)
                 to whichever family the problem
                 uses, an arch key is filtered
  --exclude      problem keys to drop from the sweep (default: none)
  --ingredients  start:stop range of the 8 ingredient (default: all eight)
                 indices to train
  --gpu          CUDA device index to pin the sweep  (default: every visible
                 to                                    device)
  --parent-only  train only the shared parent        (default: off)
                 trajectories and stop

Each flag accepts a single value or a comma-separated list; repeating a
flag accumulates values. --exclude is applied after --problem.

early and late branch off one shared parent trajectory, so whenever either
is selected the parent is trained first for that (problem, arch). It is
idempotent: an already accepted parent is detected and skipped. Use
--parent-only to stage every parent up front, then fan the children out
across GPUs with --regime early --gpu 0 and --regime late --gpu 1.
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --regime)      REGIMES_CSV="${REGIMES_CSV:+$REGIMES_CSV,}$2";    shift 2 ;;
        --problem)     PROBLEMS_CSV="${PROBLEMS_CSV:+$PROBLEMS_CSV,}$2"; shift 2 ;;
        --arch)        ARCHS_CSV="${ARCHS_CSV:+$ARCHS_CSV,}$2";          shift 2 ;;
        --exclude)     EXCLUDE_CSV="${EXCLUDE_CSV:+$EXCLUDE_CSV,}$2";    shift 2 ;;
        --ingredients) INGREDIENTS="$2";                                 shift 2 ;;
        --gpu)         GPU="$2";                                         shift 2 ;;
        --parent-only) PARENT_ONLY=1;                                    shift ;;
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

if [[ -n "$INGREDIENTS" ]]; then
    if [[ ! "$INGREDIENTS" =~ ^[0-9]+:[0-9]+$ ]]; then
        echo "--ingredients expects a start:stop range, e.g. 0:8 (got '$INGREDIENTS')." >&2
        exit 1
    fi
    export PINN_INGREDIENTS_SELECTED="$INGREDIENTS"
fi

if [[ -n "$GPU" ]]; then
    if [[ ! "$GPU" =~ ^[0-9]+$ ]]; then
        echo "--gpu expects a device index, e.g. 0 (got '$GPU')." >&2
        exit 1
    fi
    export CUDA_VISIBLE_DEVICES="$GPU"
fi

# Does this sweep need the shared parent trajectory?
NEEDS_PARENT=0
for r in "${REGIMES[@]}"; do
    [[ "$r" == "early" || "$r" == "late" ]] && NEEDS_PARENT=1
done
[[ "$PARENT_ONLY" -eq 1 ]] && NEEDS_PARENT=1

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

echo "REGIMES     = ${REGIMES[*]}"
echo "PROBLEMS    = ${PROBLEMS_CSV:-<all>}"
echo "ARCHS       = ${ARCHS_CSV:-<all valid per problem>}"
echo "EXCLUDE     = ${EXCLUDE_CSV:-<none>}"
echo "INGREDIENTS = ${INGREDIENTS:-<all eight>}"
echo "GPU         = ${GPU:-<every visible device>}"
echo "PARENT-ONLY = $([[ "$PARENT_ONLY" -eq 1 ]] && echo yes || echo no)"

# Assigned first rather than piped straight into mapfile, so a failure inside
# enumerate_pairs aborts here instead of looking like an empty sweep.
PAIRS_RAW=$(enumerate_pairs "$PROBLEMS_CSV" "$ARCHS_CSV" "$EXCLUDE_CSV" | tr -d '\r')

if [[ -z "$PAIRS_RAW" ]]; then
    echo "No (problem, arch) pairs matched the given --problem/--arch/--exclude filters." >&2
    exit 1
fi

mapfile -t PAIRS <<< "$PAIRS_RAW"
n=${#PAIRS[@]}

run_job() {  # $1=regime $2=problem $3=arch $4=script
    echo
    job_banner "$1" "$2" "$3" "$4"
    PINN_TRAINING_REGIME="$1" PINN_PROBLEM="$2" PINN_ARCH="$3" "$PY" "$4"
}

wanted() {  # $1=regime -> 0 when it was selected
    for r in "${REGIMES[@]}"; do
        [[ "$r" == "$1" ]] && return 0
    done
    return 1
}

# (problem, arch) outer, regime inner: the parent is shared by early and late,
# so it is trained once per pair rather than once per regime.
for pair in "${PAIRS[@]}"; do
    read -r problem arch <<< "$pair"

    if [[ "$PARENT_ONLY" -eq 0 ]] && wanted independent; then
        run_job independent "$problem" "$arch" "$INDEPENDENT_SCRIPT"
    fi

    if [[ "$NEEDS_PARENT" -eq 1 ]]; then
        echo
        job_banner parent "$problem" "$arch" "$PARENT_SCRIPT"
        PINN_PROBLEM="$problem" PINN_ARCH="$arch" "$PY" "$PARENT_SCRIPT"
    fi

    if [[ "$PARENT_ONLY" -eq 0 ]]; then
        for regime in early late; do
            if wanted "$regime"; then
                run_job "$regime" "$problem" "$arch" "$CHILD_SCRIPT"
            fi
        done
    fi
done

echo
echo "Done: training sweep finished ($n problem/arch pair(s) x ${#REGIMES[@]} regime(s))."
