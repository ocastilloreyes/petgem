#!/usr/bin/env bash

# ============================================================================
# PETGEM build on MareNostrum 5 (MN5)
#
# This script builds the PETGEM copy it belongs to in its build/ directory
# against one PETSc install of compile_petsc.sh, and records that install in
# build/petsc_prefix. scripts/mn5/set_env.sh of the same copy loads it, so
# copies of different PETGEM versions keep their own binaries and PETSc.
#
# Usage (on a login node):
#   bash scripts/mn5/build_petgem.sh                        # recorded PETSc, else petsc-current
#   PETSC_VERSION=3.26.0 bash scripts/mn5/build_petgem.sh   # a specific PETSc
#   USE_EXTRAE=1 bash scripts/mn5/build_petgem.sh           # the .extrae kernels
#
# Required input:
#   a copy of the repository named petgem_v<version> (include/version.h),
#   optionally followed by - or _ and a suffix (petgem_v2.2.0_test)
#   ${PETSC_BASE}/petsc-v<version>/install/petgem_env.sh (compile_petsc.sh env)
#
# Generated output:
#   build/fm.csem build/im.csem build/fm.mt build/im.mt build/fm.tdcsem
#   build/petgem [*.extrae]
#   build/petsc_prefix (PETSc install of the build)
#
# Next step:
#   sbatch scripts/run_fm.slurm   (from an example of this copy)
#
# Notes:
#   - PETSC_BASE defaults to $HOME/petsc.
#   - The build starts from scratch when build/petsc_prefix is absent or
#     names another PETSc install.
# ============================================================================

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
USE_EXTRAE="${USE_EXTRAE:-0}"
NP="${NP:-8}"

version="$(bash "$ROOT_DIR/scripts/ci/version_tag.sh")"
name="$(basename "$ROOT_DIR")"
if [[ ! "$name" =~ ^petgem_"$version"([-_].+)?$ ]]; then
  echo "ERROR: $ROOT_DIR holds PETGEM $version; name the directory petgem_$version" >&2
  exit 1
fi

# PETSc environment: PETSC_PREFIX, PETSC_VERSION, build/petsc_prefix or petsc-current.
# shellcheck source=/dev/null
source "$ROOT_DIR/scripts/mn5/set_env.sh"
petsc_prefix="$(readlink -f "$PETSC_DIR")"
petsc_version="$(awk '$2 ~ /^PETSC_VERSION_(MAJOR|MINOR|SUBMINOR)$/ { v[$2] = $3 }
  END { print v["PETSC_VERSION_MAJOR"] "." v["PETSC_VERSION_MINOR"] "." v["PETSC_VERSION_SUBMINOR"] }' \
  "$petsc_prefix/include/petscversion.h")"
echo "PETGEM $version  PETSc $petsc_version ($petsc_prefix)  build=$ROOT_DIR/build"

pin="$ROOT_DIR/build/petsc_prefix"
if [[ "$(cat "$pin" 2>/dev/null)" != "$petsc_prefix" ]]; then
  make -C "$ROOT_DIR" clean
fi
make -C "$ROOT_DIR" -j"$NP" USE_EXTRAE="$USE_EXTRAE" all
echo "$petsc_prefix" >"$pin"
echo "wrote $pin"
