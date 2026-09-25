#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export DDE_BACKEND="pytorch"

PY="${PYTHON:-python}"

ALL_SCRIPTS=(best_average_vs_best_model best_average_vs_best_model_per_k greedy_survival_curves loss_barrier interpolation_error soup_vs_barrier loss_term_decomposition selection_noise nonlinear_distortion soup_ensemble_tradeoff barrier_by_width alignment_identity soup_examples soup_improvements score_fidelity generate_score_fidelity_table generate_quality_table generate_alignment_identity_table soup_by_method generate_soup_by_method_table generate_oracle_ranking_table)

SCRIPTS_CSV=""

usage() {
    cat <<'USAGE'
Usage: run_experiments.sh [--script S[,S...]]

  --script   best_average_vs_best_model,             (default: all twenty-one)
             best_average_vs_best_model_per_k,
             greedy_survival_curves, loss_barrier,
             interpolation_error, soup_vs_barrier,
             loss_term_decomposition, selection_noise,
             nonlinear_distortion, soup_ensemble_tradeoff,
             barrier_by_width, alignment_identity,
             soup_examples, soup_improvements,
             score_fidelity,
             generate_score_fidelity_table,
             generate_quality_table,
             generate_alignment_identity_table,
             soup_by_method,
             generate_soup_by_method_table,
             generate_oracle_ranking_table

Each flag accepts a single value or a comma-separated list; repeating a
flag accumulates values.
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --script)  SCRIPTS_CSV="${SCRIPTS_CSV:+$SCRIPTS_CSV,}$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

if [[ -n "$SCRIPTS_CSV" ]]; then
    IFS=',' read -ra WANTED_SCRIPTS <<< "$SCRIPTS_CSV"
    for s in "${WANTED_SCRIPTS[@]}"; do
        known=""
        for k in "${ALL_SCRIPTS[@]}"; do [[ "$s" == "$k" ]] && known=1; done
        [[ -z "$known" ]] && { echo "Unknown script '$s'; known ones are ${ALL_SCRIPTS[*]}." >&2; exit 1; }
    done
    SCRIPTS=()
    for k in "${ALL_SCRIPTS[@]}"; do
        for s in "${WANTED_SCRIPTS[@]}"; do [[ "$s" == "$k" ]] && SCRIPTS+=("$k"); done
    done
else
    SCRIPTS=("${ALL_SCRIPTS[@]}")
fi

echo "SCRIPTS = ${SCRIPTS[*]}"

for name in "${SCRIPTS[@]}"; do
    echo
    printf '\xe2\x96\xb6 %s\n' "$name"
    "$PY" "pipeline/experiments/${name}.py"
done

echo
echo "Done: experiments finished (${#SCRIPTS[@]} script(s))."
