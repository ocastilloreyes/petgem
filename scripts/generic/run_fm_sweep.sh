#!/usr/bin/env bash

# ============================================================================
# Frequency sweep of a forward kernel without a batch scheduler
#
# fm.csem and fm.mt solve one frequency per run. This script runs one bundle
# per frequency with an MPI launcher, CONCURRENT runs at a time; a run starts
# when an earlier one completes. With HOSTFILES, run slot i uses the i-th
# hostfile, so concurrent runs go to different nodes.
#
# Usage (from the directory that holds the bundles and the parameter file):
#   PETGEM_DIR=/path/to/petgem KERNEL=fm.mt PARAMS=configs/params.txt RANKS_PER_RUN=8 CONCURRENT=2 \
#       bash /path/to/petgem/scripts/generic/run_fm_sweep.sh outputs/input_f*.h5
#
# Arguments:
#   The bundles, one per frequency.
#
# Variables:
#   PETGEM_DIR      PETGEM root (required)
#   KERNEL          fm.csem or fm.mt (required)
#   PARAMS          Options file of the kernel (required)
#   RANKS_PER_RUN   MPI ranks per bundle (default 1)
#   CONCURRENT      Runs at a time (default 1; the number of HOSTFILES when given)
#   LAUNCHER        Launch command; the rank count follows it (default "mpirun -n")
#   LAUNCHER_ARGS   Launcher options, e.g. binding (default none)
#   HOSTFILES       Space-separated hostfiles, one per run slot (default none)
#   HOSTFILE_FLAG   Launcher option of a hostfile (default -hostfile)
#   OUTPUT_DIR      Output directory (default outputs)
#   PETGEM_BIN      Directory of the kernel binaries (default PETGEM_DIR/build)
#   PETGEM_ENV      Environment file to source first (default none)
#
# Generated output:
#   OUTPUT_DIR/responses_<bundle name without input_ and .h5>.h5
#   OUTPUT_DIR/<same name>.log, the report of each run
#
# Notes:
#   - Binding: Open MPI LAUNCHER_ARGS="--map-by core --bind-to core", MPICH
#     LAUNCHER_ARGS="-bind-to core -map-by core". The Slurm version is
#     scripts/mn5/run_fm_sweep.slurm.
#   - Exits non-zero when a run fails; the other runs complete.
# ============================================================================

set -euo pipefail

KERNEL="${KERNEL:?set KERNEL=fm.csem or KERNEL=fm.mt}"
PARAMS="${PARAMS:?set PARAMS to the options file of the kernel}"
PETGEM_DIR="${PETGEM_DIR:?set PETGEM_DIR to the PETGEM root}"
RANKS_PER_RUN="${RANKS_PER_RUN:-1}"
LAUNCHER="${LAUNCHER:-mpirun -n}"
LAUNCHER_ARGS="${LAUNCHER_ARGS:-}"
HOSTFILE_FLAG="${HOSTFILE_FLAG:--hostfile}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
PETGEM_BIN="${PETGEM_BIN:-${PETGEM_DIR}/build}"
EXECUTABLE="${PETGEM_BIN}/${KERNEL}"
read -r -a hostfiles <<< "${HOSTFILES:-}"
if (( ${#hostfiles[@]} > 0 )); then
    CONCURRENT="${#hostfiles[@]}"
else
    CONCURRENT="${CONCURRENT:-1}"
fi

if [[ $# -eq 0 ]]; then
    echo "ERROR: give the bundles, one per frequency"
    exit 1
fi
if [[ ! -x "${EXECUTABLE}" ]]; then
    echo "ERROR: ${EXECUTABLE} not found (set PETGEM_BIN)"
    exit 1
fi
if [[ -n "${PETGEM_ENV:-}" ]]; then
    echo "Loading environment from:  ${PETGEM_ENV}"
    source "${PETGEM_ENV}"
fi

mkdir -p "${OUTPUT_DIR}"
read -r -a launcher <<< "${LAUNCHER}"
read -r -a launcherArgs <<< "${LAUNCHER_ARGS}"
echo "Bundles: $#, ${RANKS_PER_RUN} rank(s) each, ${CONCURRENT} at a time"

slotPid=()
names=()
for bundle in "$@"; do
    name="$(basename "${bundle}" .h5)"
    name="${name#input_}"
    slot=-1
    while (( slot < 0 )); do
        for (( s = 0; s < CONCURRENT; s++ )); do
            if [[ -z "${slotPid[$s]:-}" ]] || ! kill -0 "${slotPid[$s]}" 2> /dev/null; then
                slot=${s}
                break
            fi
        done
        (( slot >= 0 )) || wait -n || true
    done
    hostArgs=()
    if (( ${#hostfiles[@]} > 0 )); then
        hostArgs=("${HOSTFILE_FLAG}" "${hostfiles[$slot]}")
    fi
    echo "start:  ${name} (slot ${slot})"
    (
        status=0
        "${launcher[@]}" "${RANKS_PER_RUN}" "${hostArgs[@]}" "${launcherArgs[@]}" "${EXECUTABLE}" -options_file "${PARAMS}" \
            -input_filename "${bundle}" -output_dir "${OUTPUT_DIR}/" -output_filename "responses_${name}" \
            > "${OUTPUT_DIR}/${name}.log" 2>&1 || status=$?
        echo "${status}" > "${OUTPUT_DIR}/${name}.status"
    ) &
    slotPid[$slot]=$!
    names+=("${name}")
done
wait

failed=0
for name in "${names[@]}"; do
    if [[ "$(cat "${OUTPUT_DIR}/${name}.status" 2> /dev/null)" == "0" ]]; then
        echo "done:   ${name}"
    else
        echo "FAILED: ${name} (see ${OUTPUT_DIR}/${name}.log)"
        failed=$(( failed + 1 ))
    fi
    rm -f "${OUTPUT_DIR}/${name}.status"
done
echo "${failed} of ${#names[@]} runs failed"
exit $(( failed > 0 ))
