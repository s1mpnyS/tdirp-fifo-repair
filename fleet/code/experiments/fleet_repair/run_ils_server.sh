#!/usr/bin/env bash
# Run the full matched ILS experiment on one Linux server.
# Usage (from the repository root):
#   PYTHON=.venv/bin/python bash code/experiments/fleet_repair/run_ils_server.sh OUTPUT [WORKERS]
# WORKERS defaults to the number of CPUs available to it. Set CPU_LIST to the
# cores to use, e.g. CPU_LIST="0 2 4 6 8 10" for one hyperthread per P-core on a
# hybrid CPU. Each worker is one single-thread process pinned to its own CPU and
# runs all three arms of its matched pairs. Rerunning resumes every operation.
set -euo pipefail
OUT=${1:?usage: run_ils_server.sh OUTPUT [WORKERS]}
PY=${PYTHON:-python}
R=code/experiments/fleet_repair/run_ils_experiment.py
read -r -a CPUS <<< "${CPU_LIST:-$("$PY" -c 'import os; print(*sorted(os.sched_getaffinity(0)))')}"
WORKERS=${2:-${#CPUS[@]}}
if (( WORKERS < 1 || WORKERS > ${#CPUS[@]} )); then
  echo "WORKERS must be between 1 and ${#CPUS[@]}" >&2; exit 1
fi
# PREPARE_ARGS overrides the plan, e.g. the H = 6 confirmation cohort:
#   PREPARE_ARGS="--cohort confirm-h6 --families 12 --seeds 2 --arms ils_joint_greedy,ils_c"
read -r -a PREPARE <<< "${PREPARE_ARGS:---seconds 120 --seeds 5}"
[[ -f "$OUT/plan.json" ]] || "$PY" -u "$R" prepare --output "$OUT" "${PREPARE[@]}"
mkdir -p "$OUT/logs"
for op in run replay diagnose; do
  pids=()
  for ((i = 0; i < WORKERS; i++)); do
    "$PY" -u "$R" "$op" --output "$OUT" --shard "$i/$WORKERS" --cpu "${CPUS[$i]}" \
      >> "$OUT/logs/$op-$i-of-$WORKERS.log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  if (( failed )); then echo "$op failed; see $OUT/logs" >&2; exit 1; fi
  echo "$(date -Is) $op finished"
done
"$PY" -u "$R" summarize --output "$OUT" > "$OUT/logs/summarize.log"
echo "$(date -Is) summary written to $OUT/summary.json"
