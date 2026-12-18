#!/usr/bin/env bash

# ============================================================================
# Extrae trace of a kernel run
#
# This job runs the Extrae build of a kernel (build/<kernel>.extrae), merges
# the trace with mpi2prv, checks the PETGEM events and the report timers with
# tests/extrae/check_trace.py and, when paramedir is available, writes the
# time per phase, step and operation and rank. With OVERHEAD=1 the
# uninstrumented binary runs first with the same options.
#
# Usage (from the directory of an example):
#   sbatch --export=ALL,PETGEM_DIR=/path/to/petgem,KERNEL=fm.mt \
#       /path/to/petgem/scripts/mn5/run_extrae.slurm -options_file configs/params.txt ...
#
# Arguments:
#   The options of the kernel.
#
# Variables:
#   PETGEM_DIR   PETGEM root (required)
#   KERNEL       fm.csem, fm.mt, fm.tdcsem, im.csem or im.mt (required)
#   EXTRAE_HOME  Extrae install built with the MPI of PETSc (required)
#   TRACE_DIR    Directory of the trace and logs (default outputs/extrae_<kernel>_<job id>)
#   PETGEM_BIN   Directory of the kernel binaries (default PETGEM_DIR/build)
#   OVERHEAD     1 runs the uninstrumented binary first (default 0)
#   MODE         detail (every MPI call, default) or burst (computation bursts
#                longer than 500 us and MPI statistics; PETGEM events kept)
#
# Generated output:
#   TRACE_DIR/petgem.prv, .pcf, .row   merged trace
#   TRACE_DIR/run.log                  report of the traced run
#   TRACE_DIR/check.txt                check_trace.py output
#   TRACE_DIR/petgem_phases, petgem_steps, petgem_operations
#                                      time per value and rank (paramedir)
#   TRACE_DIR/plain.log                report of the uninstrumented run (OVERHEAD=1)
#
# Notes:
#   - The kernel output files go where its options say; Extrae writes its
#     intermediate files (TRACE.mpits, set-*) to TRACE_DIR.
#   - The execution environment is loaded from PETGEM_ENV when defined.
#     Otherwise, scripts/mn5/set_env.sh is used.
# ============================================================================

#SBATCH --job-name=petgem_extrae
#SBATCH --output=outputs/extrae_%j.out
#SBATCH --error=outputs/extrae_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=56
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00

# Adapt these settings to your HPC system.
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QUEUE>

set -euo pipefail

PETGEM_DIR="$(cd "${PETGEM_DIR:?set PETGEM_DIR to the PETGEM root}" && pwd)"
KERNEL="${KERNEL:?set KERNEL to fm.csem, fm.mt, fm.tdcsem, im.csem or im.mt}"
PETGEM_BIN="${PETGEM_BIN:-${PETGEM_DIR}/build}"
OVERHEAD="${OVERHEAD:-0}"
MODE="${MODE:-detail}"
[[ "${MODE}" == detail || "${MODE}" == burst ]] || { echo "ERROR: MODE must be detail or burst"; exit 1; }
BURST=no
[[ "${MODE}" == burst ]] && BURST=yes
case "${KERNEL}" in
  im.*) EXPECT=1-5,7,9 ;;
  *)    EXPECT=1-9 ;;
esac

# Load the runtime environment.
ENV_FILE="${PETGEM_ENV:-${PETGEM_DIR}/scripts/mn5/set_env.sh}"
echo "Loading environment from:  ${ENV_FILE}"
source "${ENV_FILE}"
: "${EXTRAE_HOME:?set EXTRAE_HOME to the Extrae install}"

for exe in "${PETGEM_BIN}/${KERNEL}.extrae" "${EXTRAE_HOME}/bin/mpi2prv"; do
  [[ -x "${exe}" ]] || { echo "ERROR: ${exe} not found"; exit 1; }
done
if [[ "${OVERHEAD}" == 1 && ! -x "${PETGEM_BIN}/${KERNEL}" ]]; then
  echo "ERROR: ${PETGEM_BIN}/${KERNEL} not found (OVERHEAD=1)"
  exit 1
fi

TRACE_DIR="${TRACE_DIR:-outputs/extrae_${KERNEL}_${SLURM_JOB_ID}}"
mkdir -p "${TRACE_DIR}"
TRACE_DIR="$(cd "${TRACE_DIR}" && pwd)"

# Extrae configuration of the repository with the install, trace directory and mode of this job
sed -e "s|home=\"[^\"]*\"|home=\"${EXTRAE_HOME}\"|" \
    -e "s|<temporal-directory enabled=\"yes\">[^<]*<|<temporal-directory enabled=\"yes\">${TRACE_DIR}<|" \
    -e "s|<final-directory enabled=\"yes\">[^<]*<|<final-directory enabled=\"yes\">${TRACE_DIR}<|" \
    -e "s|initial-mode=\"[a-z]*\"|initial-mode=\"${MODE}\"|" \
    -e "s|<burst enabled=\"[a-z]*\"|<burst enabled=\"${BURST}\"|" \
    "${PETGEM_DIR}/tests/extrae/extrae.xml" > "${TRACE_DIR}/extrae.xml"

if [[ "${OVERHEAD}" == 1 ]]; then
  echo "Uninstrumented run: ${TRACE_DIR}/plain.log"
  srun --hint=nomultithread --kill-on-bad-exit=1 "${PETGEM_BIN}/${KERNEL}" "$@" > "${TRACE_DIR}/plain.log" 2>&1
fi

echo "Traced run: ${TRACE_DIR}/run.log"
export EXTRAE_CONFIG_FILE="${TRACE_DIR}/extrae.xml"
export LD_LIBRARY_PATH="${EXTRAE_HOME}/lib:${LD_LIBRARY_PATH:-}"
srun --hint=nomultithread --kill-on-bad-exit=1 "${PETGEM_BIN}/${KERNEL}.extrae" "$@" > "${TRACE_DIR}/run.log" 2>&1

cd "${TRACE_DIR}"
"${EXTRAE_HOME}/bin/mpi2prv" -f TRACE.mpits -o petgem.prv > merge.log 2>&1
python3 -I "${PETGEM_DIR}/tests/extrae/check_trace.py" petgem.prv --expect "${EXPECT}" --log run.log | tee check.txt

if command -v paramedir > /dev/null; then
  for level in phases steps operations; do
    paramedir petgem.prv "${PETGEM_DIR}/tests/extrae/petgem_${level}.cfg" > /dev/null
  done
fi

if [[ "${OVERHEAD}" == 1 ]]; then
  total() { grep -E '^ +Total += ' "$1" | tail -1 | awk '{print $3}'; }
  echo "Total: uninstrumented $(total plain.log), traced $(total run.log)" | tee -a check.txt
fi
du -sh "${TRACE_DIR}"
