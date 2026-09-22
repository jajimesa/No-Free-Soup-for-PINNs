
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

INGREDIENTS_ROOT="outputs/ingredients"
SOUPS_ROOT="outputs/soups"
ONLY_PENDING=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --pending) ONLY_PENDING=1; shift ;;
        -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown flag: $1 (see --help)" >&2; exit 1 ;;
    esac
done

RANKING_CSV="$INGREDIENTS_ROOT/ranking.csv"
SOUPS_CSV="$SOUPS_ROOT/soups.csv"
GREEDY_HISTORY_CSV="$SOUPS_ROOT/greedy_history.csv"

GRID=$(PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'EOF'
import ast

def assigns(path):
    env = {}
    for node in ast.walk(ast.parse(open(path).read())):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            env[node.targets[0].id] = node.value
    return env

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

row_counts() {  # $1=regime $2=problem $3=arch -> sets ranking_n soups_have greedy_have soups_expected greedy_expected
    ranking_n=0; soups_have=0; greedy_have=0
    [[ -f "$RANKING_CSV" ]]        && ranking_n=$(grep -c "^${1},${2},${3}," "$RANKING_CSV" || true)
    # problem/arch sit after soup_regime (and soup_type/matching_type) in these two CSVs.
    [[ -f "$SOUPS_CSV" ]]          && soups_have=$(grep -c -E "^${1},[^,]*,[^,]*,[^,]*,${2},${3}," "$SOUPS_CSV" || true)
    [[ -f "$GREEDY_HISTORY_CSV" ]] && greedy_have=$(grep -c -E "^${1},[^,]*,[^,]*,${2},${3}," "$GREEDY_HISTORY_CSV" || true)
    # ensemble is L2-only; naive/git_rebasin/sign_rebasin get physics+L2, and
    # git_rebasin/sign_rebasin each double up on weight/activation matching.
    greedy_expected=$((11 * ranking_n))
    soups_expected=$((22 * ranking_n))
}

print_row() {  # $1=regime $2=problem $3=arch
    local status
    total=$((total + 1))
    if [ "$ranking_n" -eq 0 ]; then
        status="NO RANKING YET"
    elif [ "$soups_have" -lt "$soups_expected" ] || [ "$greedy_have" -lt "$greedy_expected" ]; then
        local missing=()
        [ "$soups_have" -lt "$soups_expected" ]  && missing+=("soups $soups_have/$soups_expected")
        [ "$greedy_have" -lt "$greedy_expected" ] && missing+=("greedy_history $greedy_have/$greedy_expected")
        status="PENDING: ${missing[*]}"
    else
        status="OK"
        complete=$((complete + 1))
        [ "$ONLY_PENDING" -eq 1 ] && return 0
    fi
    printf "%-11s %-16s %-5s | %-10s %-10s %-14s | %s\n" \
        "$1" "$2" "$3" "$ranking_n" "$soups_have" "$greedy_have" "$status"
}

printf "%-11s %-16s %-5s | %-10s %-10s %-14s | %s\n" \
    TRAINING_REGIME PROBLEM ARCH RANKING_N SOUPS GREEDY_HISTORY STATUS
total=0; complete=0
while read -r regime prob arch; do
    [ -n "$regime" ] || continue
    row_counts "$regime" "$prob" "$arch"
    print_row "$regime" "$prob" "$arch"
done <<< "$GRID"

echo
echo "Reported: $complete / $total configs have both soups.csv and greedy_history.csv rows"
