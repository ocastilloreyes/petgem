#!/usr/bin/env bash

# ============================================================================
# Preprocessing job inside the petgem-env image on MareNostrum 5 (MN5)
#
# This job runs one command with scripts/mn5/sif_exec.sh on one node, for
# preprocessing that exceeds a login node (gmsh meshes, utils/preprocess.py
# on large meshes).
#
# Usage (from the directory the command expects):
#   sbatch --account=<account> --qos=<queue> --export=ALL,PETGEM_DIR=/path/to/petgem \
#       /path/to/petgem/scripts/mn5/run_sif.slurm <command> [args...]
#
#   (from the repository root)
#   sbatch --account=<account> --qos=<queue> --export=ALL,PETGEM_DIR=$PWD \
#       scripts/mn5/run_sif.slurm bash examples/fm_csem_marine/scripts/build_bundles.sh 1
#   sbatch --account=<account> --qos=<queue> --cpus-per-task=32 --export=ALL,PETGEM_DIR=$PWD \
#       scripts/mn5/run_sif.slurm python3 utils/preprocess.py -mode fm.mt ...
#
#   PETGEM_DIR     PETGEM root (required)
#   SIF, SIF_BIND  as in sif_exec.sh
#
# Generated output:
#   sif_<jobid>.out, sif_<jobid>.err and the files of the command
#
# Notes:
#   - Memory is 2 GB per requested core on standard MN5 nodes:
#     --cpus-per-task sets the memory of the job.
# ============================================================================

#SBATCH --job-name=petgem_sif
#SBATCH --output=sif_%j.out
#SBATCH --error=sif_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00

# Adapt these settings to your HPC system.
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=<QUEUE>

set -euo pipefail

[[ $# -gt 0 ]] || { echo "usage: sbatch run_sif.slurm <command> [args...]"; exit 2; }

PETGEM_DIR="$(cd "${PETGEM_DIR:?set PETGEM_DIR to the PETGEM root}" && pwd)"

bash "${PETGEM_DIR}/scripts/mn5/sif_exec.sh" "$@"
