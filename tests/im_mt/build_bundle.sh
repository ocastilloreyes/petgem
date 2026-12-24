#!/usr/bin/env bash

# ============================================================================
# Layered MT inversion test: input bundles
#
# This script meshes mesh.geo with gmsh, retags the cells by centroid,
# writes the analytic 1D impedance and tipper of the layered model as the
# observed data and calls utils/preprocess.py -mode im.mt twice:
#
#   input_1d.h5     starting model = the layered model (block as layer 1)
#   input_block.h5  starting model = the layered model with a conductive block
#
# Usage (from the repository root):
#   bash tests/im_mt/build_bundle.sh [OUTDIR]
#
#   OUTDIR  output directory (default tests/im_mt)
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUTDIR="${1:-$SCRIPT_DIR}"

command -v gmsh    >/dev/null || { echo "ERROR: gmsh not found."; exit 1; }
command -v python3 >/dev/null || { echo "ERROR: python3 not found."; exit 1; }

WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
cp "$SCRIPT_DIR"/mesh.geo "$SCRIPT_DIR"/receivers.txt "$SCRIPT_DIR"/mt_frequencies.txt \
   "$SCRIPT_DIR"/sigmas_1d.txt "$SCRIPT_DIR"/sigmas_block.txt "$WORK/"
gmsh -3 -o "$WORK/base.msh" "$WORK/mesh.geo" >/dev/null
python3 "$SCRIPT_DIR/make_case.py" retag "$WORK/base.msh" "$WORK/mesh.msh"
python3 "$SCRIPT_DIR/make_case.py" observed "$WORK/receivers.txt" "$WORK/mt_frequencies.txt" \
    "$WORK/sigmas_1d.txt" "$WORK/observed.h5"
for MODEL in 1d block; do
  python3 "$ROOT_DIR/utils/preprocess.py" -mode im.mt -order 1 \
      -case_dir "$WORK" -mesh_filename mesh.msh \
      -receiver_filename receivers.txt -mt_frequency_filename mt_frequencies.txt \
      -observed_filename observed.h5 -sigma_file "sigmas_$MODEL.txt" \
      -input_filename "input_$MODEL.h5" -params_filename "params_$MODEL.txt" >/dev/null
  mv "$WORK/input_$MODEL.h5" "$OUTDIR/"
  echo "wrote $OUTDIR/input_$MODEL.h5"
done
