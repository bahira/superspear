#!/usr/bin/env bash
# Reproduce the three hardware benches with fixed seeds, one entry point.
# Usage: scripts/bench_repro.sh [tasks] [seeds]
set -euo pipefail
cd "$(dirname "$0")/.."
TASKS="${1:-}"
SEEDS="${2:-1,2,3,4,5}"
mkdir -p REPORTS

echo "== wall-clock =="
npx tsx scripts/bench-wallclock.ts $TASKS | tee REPORTS/bench-wallclock.md

echo "== fast slots =="
npx tsx scripts/bench-fast-slots.ts --md $TASKS | tee REPORTS/bench-fast-slots.md

echo "== multi-seed =="
MS="--seeds=$SEEDS"
[ -n "$TASKS" ] && MS="$MS --tasks=$TASKS"
npx tsx scripts/bench-multiseed.ts $MS | tee REPORTS/bench-multiseed.md
