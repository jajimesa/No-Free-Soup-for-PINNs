#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

INGREDIENTS_ROOT="outputs/ingredients"
PARENT_ROOT="$INGREDIENTS_ROOT/parent"
ONLY_PENDING=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --pending) ONLY_PENDING=1; shift ;;
        -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown flag: $1 (see --help)" >&2; exit 1 ;;
    esac
done

INGREDIENTS_CSV="$INGREDIENTS_ROOT/ingredients.csv"

PYTHON_AST=$(cat <<'EOF'
import ast

def assigns(path):
    env = {}
    for node in ast.walk(ast.parse(open(path).read())):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            env[node.targets[0].id] = node.value
    return env
EOF
)

N_CHILDREN=$(python3 - <<EOF
$PYTHON_AST
print(ast.literal_eval(assigns("configuration/determinism.py")["N_CHILDREN"]))
EOF
)
N_CHILDREN=$(tr -d '\r' <<< "$N_CHILDREN")

GRID=$(python3 - <<EOF
$PYTHON_AST

arch = assigns("configuration/architectures.py")

def resolve(node):
    if isinstance(node, ast.Name):
        return resolve(arch[node.id])
    return ast.literal_eval(node)

pa = arch["PROBLEM_ARCHS"]
for regime in ("independent", "early", "late"):
    for key, val in zip(pa.keys, pa.values):
        problem = ast.literal_eval(key)
        for a in resolve(val):
            print(regime, problem, a)
EOF
)
GRID=$(tr -d '\r' <<< "$GRID")

counts() {  # $1=regime $2=problem $3=arch -> sets done_n accepted_n csv_n parent_ok
    local dir="$INGREDIENTS_ROOT/$1/$2/$3"
    done_n=0; accepted_n=0; csv_n=0; parent_ok="-"

    if [ -d "$dir" ]; then
        done_n=$(find "$dir" -mindepth 3 -maxdepth 3 -name .done 2>/dev/null | wc -l)
        accepted_n=$(find "$dir" -mindepth 3 -maxdepth 3 -name config.json \
            -exec grep -l '"accepted": true' {} + 2>/dev/null | wc -l || true)
    fi
    [[ -f "$INGREDIENTS_CSV" ]] && csv_n=$(grep -c "^${1},${2},${3}," "$INGREDIENTS_CSV" || true)

    # early and late branch off one shared parent, so their rows report it too.
    if [ "$1" != "independent" ]; then
        parent_ok="no"
        local parent_dir="$PARENT_ROOT/$2/$3"
        if [ -d "$parent_dir" ]; then
            local n
            n=$(find "$parent_dir" -mindepth 2 -maxdepth 2 -name config.json \
                -exec grep -l '"accepted": true' {} + 2>/dev/null | wc -l || true)
            [ "$n" -gt 0 ] && parent_ok="yes"
        fi
    fi
}

print_row() {  # $1=regime $2=problem $3=arch
    local status
    total=$((total + 1))
    if [ "$parent_ok" = "no" ]; then
        status="NO PARENT YET"
    elif [ "$accepted_n" -eq 0 ]; then
        status="NOT TRAINED"
    elif [ "$accepted_n" -lt "$N_CHILDREN" ]; then
        status="PENDING: $accepted_n/$N_CHILDREN accepted"
    elif [ "$csv_n" -ne "$N_CHILDREN" ]; then
        status="PENDING: ingredients.csv"
    else
        status="OK"
        complete=$((complete + 1))
        [ "$ONLY_PENDING" -eq 1 ] && return 0
    fi
    printf "%-11s %-16s %-5s | %-8s %-10s %-8s %-8s | %s\n" \
        "$1" "$2" "$3" "$done_n" "$accepted_n" "$csv_n" "$parent_ok" "$status"
}

printf "%-11s %-16s %-5s | %-8s %-10s %-8s %-8s | %s\n" \
    TRAINING_REGIME PROBLEM ARCH DONE ACCEPTED CSV PARENT STATUS
total=0; complete=0
while read -r regime prob arch; do
    [ -n "$regime" ] || continue
    counts "$regime" "$prob" "$arch"
    print_row "$regime" "$prob" "$arch"
done <<< "$GRID"

echo
echo "Reported: $complete / $total configs have all $N_CHILDREN ingredients in ingredients.csv"
