#!/usr/bin/env bash

# ============================================================================
# Frequency sweep of a forward kernel in one allocation
#
# fm.csem and fm.mt solve one frequency per run. This job runs one bundle
# per frequency, each as its own job step on NODES_PER_RUN whole nodes; the
# steps start together and the job waits for all of them. Steps beyond
# nodes / NODES_PER_RUN start when an earlier step frees its nodes.
#
# Usage (from the directory that holds the bundles and the parameter file):
#   sbatch --nodes=12 --export=ALL,PETGEM_DIR=/path/to/petgem,KERNEL=fm.mt,NODES_PER_RUN=2,PARAMS=configs/params.txt \
#       /path/to/petgem/scripts/mn5/run_fm_sweep.slurm outputs/input_f*.h5
#
# Arguments:
#   The bundles, one per frequency.
#
# Variables:
#   PETGEM_DIR      PETGEM root (required)
#   KERNEL          fm.csem or fm.mt (required)
#   PARAMS          Options file of the kernel (required)
#   NODES_PER_RUN   Whole nodes per bundle (default 1)
#   OUTPUT_DIR      Output directory (default outputs)
#   PETGEM_BIN      Directory of the kernel binaries (default PETGEM_DIR/build)
#
# Generated output:
#   OUTPUT_DIR/responses_<bundle name without input_ and .h5>.h5
#   OUTPUT_DIR/<same name>.log, the report of each run
#
# Notes:
#   - The tasks per node and CPUs per task of the allocation apply to every
#     step: 56 x 2 leaves 4 GB per rank for MUMPS, 112 x 1 suits PCBDDC.
#   - The execution environment is loaded from PETGEM_ENV when defined.
#     Otherwise, scripts/mn5/set_env.sh is used.
#   - The job fails when a run fails; the other runs complete.
# ============================================================================

#SBATCH --job-name=fm_sweep
#SBATCH --output=outputs/fm_sweep_%j.out
#SBATCH --error=outputs/fm_sweep_%j.err
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=56
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00
#SBATCH --exclusive

# Adapt these settings to your HPC system.
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QUEUE>

set -euo pipefail

KERNEL="${KERNEL:?set KERNEL=fm.csem or KERNEL=fm.mt}"
PARAMS="${PARAMS:?set PARAMS to the options file of the kernel}"
NODES_PER_RUN="${NODES_PER_RUN:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
PETGEM_DIR="${PETGEM_DIR:?set PETGEM_DIR to the PETGEM root}"
PETGEM_BIN="${PETGEM_BIN:-${PETGEM_DIR}/build}"
EXECUTABLE="${PETGEM_BIN}/${KERNEL}"

if [[ $# -eq 0 ]]; then
    echo "ERROR: give the bundles, one per frequency"
    exit 1
fi
if [[ ! -x "${EXECUTABLE}" ]]; then
    echo "ERROR: ${EXECUTABLE} not found (set PETGEM_BIN)"
    exit 1
fi
if (( SLURM_JOB_NUM_NODES % NODES_PER_RUN != 0 )); then
    echo "ERROR: ${SLURM_JOB_NUM_NODES} nodes are not a multiple of NODES_PER_RUN=${NODES_PER_RUN}"
    exit 1
fi

# Load the runtime environment.
ENV_FILE="${PETGEM_ENV:-${PETGEM_DIR}/scripts/mn5/set_env.sh}"
echo "Loading environment from:  ${ENV_FILE}"
source "${ENV_FILE}"

mkdir -p "${OUTPUT_DIR}"
echo "Bundles: $#, ${NODES_PER_RUN} node(s) each, $(( SLURM_JOB_NUM_NODES / NODES_PER_RUN )) at a time"

pids=()
names=()
for bundle in "$@"; do
    name="$(basename "${bundle}" .h5)"
    name="${name#input_}"
    srun --exact --nodes="${NODES_PER_RUN}" --ntasks=$(( NODES_PER_RUN * SLURM_NTASKS_PER_NODE )) \
        --cpus-per-task="${SLURM_CPUS_PER_TASK}" --distribution=block:block --hint=nomultithread \
        "${EXECUTABLE}" -options_file "${PARAMS}" -input_filename "${bundle}" \
        -output_dir "${OUTPUT_DIR}/" -output_filename "responses_${name}" > "${OUTPUT_DIR}/${name}.log" 2>&1 &
    pids+=($!)
    names+=("${name}")
done

failed=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        echo "done:   ${names[$i]}"
    else
        echo "FAILED: ${names[$i]} (see ${OUTPUT_DIR}/${names[$i]}.log)"
        failed=$(( failed + 1 ))
    fi
done
echo "${failed} of ${#pids[@]} runs failed"
exit $(( failed > 0 ))
