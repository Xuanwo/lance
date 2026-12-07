#!/usr/bin/env bash
set -euo pipefail

artifact_dir=$(cd -- "$(dirname -- "$0")" && pwd)
main_binary=${1:?expected main example binary path}
candidate_binary=${2:?expected candidate example binary path}
benchmark_cpu=${3:?expected CPU number for pinned, serial searches}
passes=${4:-25}
graph="$artifact_dir/graph.arrow"

if [[ ! -f "$graph" ]]; then
    env -u LANCE_DISABLE_AMX "$main_binary" build "$graph"
fi
sha256sum "$graph"

run_arm() {
    local round=$1 arm=$2 binary=$3
    printf 'round=%s arm=%s\n' "$round" "$arm"
    env -u LANCE_DISABLE_AMX taskset -c "$benchmark_cpu" "$binary" measure "$graph" "$passes"
}

for round in 1 2 3 4 5; do
    if (( round % 2 == 1 )); then
        run_arm "$round" main "$main_binary"
        run_arm "$round" candidate "$candidate_binary"
    else
        run_arm "$round" candidate "$candidate_binary"
        run_arm "$round" main "$main_binary"
    fi
done

printf 'arm=candidate_disabled\n'
LANCE_DISABLE_AMX=1 taskset -c "$benchmark_cpu" "$candidate_binary" measure "$graph" "$passes"
