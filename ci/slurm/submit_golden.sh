#!/bin/bash
# submit_golden.sh — the golden replay of this checkout on a cluster node, pinned to the node of a replayed record set, or the
# recording of a new set on a named node from a confirmed commit (ci/golden/README.md). Run from the repository root:
#
#   bash ci/slurm/submit_golden.sh <set>                       # replay against platforms/<set>/ on its node
#   bash ci/slurm/submit_golden.sh --record <node> <commit>    # record a set for <node>'s CPU from a confirmed commit
#
# The reference set (records/) is the desktop's and replays there, without Slurm (ci/golden/replay.jl). The environment:
# VGTK_SLURM_PARTITION/ACCOUNT and SBATCH_EXTRA as for submit_suites.sh.
set -euo pipefail
[ -f ci/slurm/common.sh ] || { echo "run from the repository root"; exit 2; }
source ci/slurm/common.sh   # sbatch_site_options
LOGS=${VGTK_SUITE_LOGS:-ci/slurm/logs}
source ci/slurm/logdir.sh
COMMIT=$(git rev-parse HEAD)
if [ "${1:-}" = "--record" ]; then
  NODE=${2:?usage: submit_golden.sh --record <node> <confirmed commit>}; CONFIRMED=${3:?usage: submit_golden.sh --record <node> <confirmed commit>}
  MODE=record
else
  SET=${1:?usage: submit_golden.sh <set> | --record <node> <confirmed commit>}
  F=ci/golden/platforms/$SET/PLATFORM.toml
  [ -f "$F" ] || { echo "no replayed record set $SET ($F)"; exit 2; }
  NODE=$(sed -n 's/^node *= *"\(.*\)".*/\1/p' "$F")
  [ -n "$NODE" ] || { echo "$F states no node"; exit 2; }
  MODE=replay; CONFIRMED=
fi
D=$(new_logdir "$LOGS" "${COMMIT:0:8}-golden-$MODE")
OPTS=(--parsable --nodelist="$NODE" --output="$D/slurm-%j.out")
sbatch_site_options
J=$(VGTK_GOLDEN_MODE=$MODE VGTK_GOLDEN_COMMIT=$CONFIRMED VGTK_GOLDEN_LOG="$D/golden.log" \
      sbatch "${OPTS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} ci/slurm/golden.sbatch)
echo "commit   $COMMIT"
echo "mode     $MODE (node $NODE)"
echo "job      ${J%%;*}"
echo "log      $D/golden.log"
