#!/bin/bash
# golden.sbatch — the golden replay (ci/golden/replay.jl) or the recording of a replayed record set
# (ci/golden/record_platform.jl) as one Slurm task, CPU only, one Julia thread and one BLAS thread. The records are exact for
# the CPU they were made on, so the task must run on the record set's node: submit it through submit_golden.sh, which pins it
# (--nodelist) from the set's PLATFORM.toml; the harness itself refuses a CPU without a set.
#   VGTK_GOLDEN_MODE   replay (default) or record
#   VGTK_GOLDEN_COMMIT the confirmed commit (record only)
#   VGTK_GOLDEN_LOG    the log file (set by submit_golden.sh)
#SBATCH --gres=none
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --job-name=vgtk-golden
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root (submit_golden.sh does)}"
source ci/slurm/common.sh
log=${VGTK_GOLDEN_LOG:?set by submit_golden.sh}
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
export JULIA_LOAD_PATH="@:$PWD:@stdlib"
t0=$(date +%s)
log_header golden "$log" "${VGTK_GOLDEN_MODE:-replay}"
locked_instantiate VisualGeometryToolkitEstimation/test "$log"
case ${VGTK_GOLDEN_MODE:-replay} in
  replay) "$JULIA" -t 1 --startup-file=no --project=VisualGeometryToolkitEstimation/test ci/golden/replay.jl >> "$log" 2>&1 ;;
  record) "$JULIA" -t 1 --startup-file=no --project=VisualGeometryToolkitEstimation/test ci/golden/record_platform.jl \
            "${VGTK_GOLDEN_COMMIT:?record: the confirmed commit}" >> "$log" 2>&1 ;;
  *) echo "VGTK_GOLDEN_MODE is replay or record, got ${VGTK_GOLDEN_MODE}" >> "$log"; false ;;
esac
rc=$?
log_trailer golden "$log" "$t0" $rc "${VGTK_GOLDEN_MODE:-replay}"
exit $rc
