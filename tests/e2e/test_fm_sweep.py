"""scripts/generic/run_fm_sweep.sh on the unit cube.

Three copies of the unit-cube bundle and one missing bundle, 2 runs at a
time, order 1, direct LU: the three runs give the same responses, the
missing bundle fails, and the script exits non-zero after the other runs.
"""
import os
import shutil
import subprocess

import numpy as np
import pytest

import fmcsem_testlib as lib

SCRIPT = lib.REPO_ROOT / "scripts" / "generic" / "run_fm_sweep.sh"


@pytest.mark.e2e
def test_generic_sweep(fm_csem_binary, unit_cube, h5py_mod, tmp_path):
    names = ["a", "b", "c"]
    for name in names:
        shutil.copy(lib.INPUT_BUNDLE, tmp_path / f"input_{name}.h5")
    params = tmp_path / "params.txt"
    lines, tokens = ["-order 1"], list(lib.DIRECT_SOLVER)
    while tokens:
        option = tokens.pop(0)
        lines.append(option + (" " + tokens.pop(0) if tokens and not tokens[0].startswith("-") else ""))
    params.write_text("\n".join(lines) + "\n")
    env = dict(os.environ, PETGEM_DIR=str(lib.REPO_ROOT), PETGEM_BIN=str(fm_csem_binary.parent), KERNEL=fm_csem_binary.name,
               PARAMS=str(params), RANKS_PER_RUN="1", CONCURRENT="2", OUTPUT_DIR=str(tmp_path / "out"))
    bundles = [str(tmp_path / f"input_{name}.h5") for name in [*names, "missing"]]
    proc = subprocess.run(["bash", str(SCRIPT), *bundles], capture_output=True, text=True, timeout=900, cwd=str(tmp_path), env=env)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "1 of 4 runs failed" in proc.stdout
    assert "FAILED: missing" in proc.stdout
    with h5py_mod.File(str(tmp_path / "out" / "responses_a.h5"), "r") as f:
        ref = np.asarray(f["sources/src1/fields/Ex"])
    for name in names[1:]:
        assert f"done:   {name}" in proc.stdout
        with h5py_mod.File(str(tmp_path / "out" / f"responses_{name}.h5"), "r") as f:
            np.testing.assert_array_equal(np.asarray(f["sources/src1/fields/Ex"]), ref)
