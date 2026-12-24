#!/usr/bin/env bash

# ============================================================================
# Command inside the petgem-env image (Singularity/Apptainer)
#
# This script runs a command inside petgem-env.sif, the CI image (gmsh,
# petsc4py, meshio, h5py, PETSc with MPICH) converted to Singularity. The
# repository, the current directory and SIF_BIND are bound at their own
# paths, so the command and its file arguments are the same as outside the
# container.
#
# Usage:
#   bash scripts/mn5/sif_exec.sh <command> [args...]
#
#   bash scripts/mn5/sif_exec.sh python3 utils/preprocess.py -mode fm.csem ...
#   bash scripts/mn5/sif_exec.sh bash examples/fm_mt_hill/scripts/build_bundles.sh
#
#   SIF       image (default <repository>/petgem-env.sif)
#   SIF_BIND  extra bind paths, comma-separated (default: /gpfs/scratch and
#             /gpfs/projects when they exist)
#
# Notes:
#   - The image is built from docker/ci-image.txt on a machine with internet:
#       apptainer build petgem-env.sif docker://$(cat docker/ci-image.txt)
#   - The host environment is not passed (--cleanenv): the PETSC_DIR and
#     PYTHONPATH of the MareNostrum 5 (MN5) modules would replace those of the image.
#   - The kernels of the image use its MPICH without Slurm or fabric support.
#     Use them for single-node checks only. Production runs use the native
#     build (compile_petsc.sh, build_petgem.sh).
#   - On MN5, 'module load singularity' is run when no runtime is found.
# ============================================================================

set -euo pipefail

[[ $# -gt 0 ]] || { echo "usage: $0 <command> [args...]" >&2; exit 2; }

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SIF="${SIF:-$ROOT_DIR/petgem-env.sif}"
[[ -f "$SIF" ]] || { echo "ERROR: Singularity image not found: $SIF (set SIF)" >&2; exit 1; }

runtime="$(command -v apptainer || command -v singularity || true)"
if [[ -z "$runtime" ]] && type module >/dev/null 2>&1; then
  module load singularity >/dev/null 2>&1 || true
  runtime="$(command -v apptainer || command -v singularity || true)"
fi
[[ -n "$runtime" ]] || { echo "ERROR: neither apptainer nor singularity found" >&2; exit 1; }

if [[ -z "${SIF_BIND+x}" ]]; then
  SIF_BIND=""
  for d in /gpfs/scratch /gpfs/projects; do
    [[ -d "$d" ]] && SIF_BIND="${SIF_BIND:+$SIF_BIND,}$d"
  done
fi
binds="$ROOT_DIR,$PWD${SIF_BIND:+,$SIF_BIND}"

exec "$runtime" exec --cleanenv --bind "$binds" --pwd "$PWD" "$SIF" "$@"
