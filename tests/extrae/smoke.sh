#!/usr/bin/env bash

# ============================================================================
# Extrae smoke
#
# Runs the Extrae builds of the kernels on the test bundles, merges each trace
# with mpi2prv and checks the PETGEM events and the report timers with
# check_trace.py:
#
#   fm.csem    fm_csem_unit_cube, 2 ranks
#   fm.mt      tests/mt, 2 ranks
#   fm.tdcsem  tests/tdcsem, 2 ranks
#   im.mt      tests/im_mt block model, 1 iteration, 2 teams on 4 ranks
#
# Usage:
#   bash tests/extrae/smoke.sh [BUILD_DIR]     (default: build)
#
# Needs EXTRAE_HOME and a USE_EXTRAE=1 build. Missing bundles are built with
# their build scripts. The traces are written to a temporary directory,
# printed at the end.
#
# Exit status:
#   0  traces produced and checked
#   1  a run, merge or check failed
# ============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="$(cd "${1:-$REPO_ROOT/build}" && pwd)"
: "${EXTRAE_HOME:?EXTRAE_HOME is not set}"

export EXTRAE_CONFIG_FILE="$REPO_ROOT/tests/extrae/extrae.xml"
export LD_LIBRARY_PATH="$EXTRAE_HOME/lib:${LD_LIBRARY_PATH:-}"

CUBE="$REPO_ROOT/examples/fm_csem_unit_cube/outputs/input.h5"
MT="$REPO_ROOT/tests/mt/input.h5"
TD="$REPO_ROOT/tests/tdcsem/input.h5"
IMMT="$REPO_ROOT/tests/im_mt/input_block.h5"
DIRECT=(-dm_mat_type aij -ksp_type preonly -pc_type lu -pc_factor_mat_solver_type mumps)

[ -f "$CUBE" ] || bash "$REPO_ROOT/examples/fm_csem_unit_cube/scripts/build_bundles.sh"
[ -f "$MT" ] || bash "$REPO_ROOT/tests/mt/build_bundle.sh"
[ -f "$TD" ] || bash "$REPO_ROOT/tests/tdcsem/build_bundle.sh"
[ -f "$IMMT" ] || bash "$REPO_ROOT/tests/im_mt/build_bundle.sh"

work="$(mktemp -d)"

# run NAME NP KERNEL EXPECT ARGS...
run() {
  local name="$1" np="$2" kernel="$3" expect="$4"
  shift 4
  mkdir -p "$work/$name"
  cd "$work/$name"
  mpirun -n "$np" "$BUILD_DIR/$kernel.extrae" -output_dir ./ -output_filename extrae_smoke "$@" > run.log 2>&1 ||
    { cat run.log; exit 1; }
  test -f TRACE.mpits -a -d set-0 || { echo "FAIL $name: no TRACE.mpits or set-0 in $work/$name"; exit 1; }
  "$EXTRAE_HOME/bin/mpi2prv" -f TRACE.mpits -o petgem.prv > merge.log 2>&1 || { cat merge.log; exit 1; }
  echo "== $name"
  python3 -I "$REPO_ROOT/tests/extrae/check_trace.py" petgem.prv --expect "$expect" --log run.log
}

run fm_csem 2 fm.csem 1-9 -input_filename "$CUBE" -order 1 -dm_mat_type aij -ksp_type preonly -pc_type jacobi
run fm_mt 2 fm.mt 1-9 -input_filename "$MT" -order 1 "${DIRECT[@]}"
run fm_tdcsem 2 fm.tdcsem 1-9 -input_filename "$TD" -order 1 -tdcsem_t_end 1.0e-2 -tdcsem_atsd_steps 25 \
  -tdcsem_atsd_rtol 0.01 "${DIRECT[@]}"
run im_mt 4 im.mt 1-5,7,9 -input_filename "$IMMT" -order 1 -im_max_iter 1 -im_lbfgs_memory 2 -im_lambda 0.1 \
  -im_mt_components Zxy,Zyx -im_precond_probes 16 -petgem_teams 2 "${DIRECT[@]}"
echo "Traces: $work/*/petgem.prv"
