"""Diagonal L-BFGS preconditioner of im.csem on the reduced im_csem_block bundle.

The observed Ex keeps receivers 0-3 and sets the rest to NaN, so every
frequency has 8 real data with probe indices 0-7: 8 probes give the exact
Gauss-Newton diagonal. At the two most sensitive cells, hessian_diagonal
matches 2 sum W^2 |dd/dX_i|^2 / Ndata, the derivatives from central
differences of the predicted Ex at the -im_restart models X = +-eps e_i.
The preconditioned run lowers the RMS and reports the extra solves.

Same run settings as test_im_components.py: order 1, 1 and 10 Hz, MUMPS, 2 ranks.
"""
import re
import shutil

import numpy as np
import pytest

from fmcsem_testlib import DIRECT_SOLVER, REPO_ROOT, find_binary, run_kernel

pytestmark = pytest.mark.slow

BUNDLE = REPO_ROOT / "tests" / "im" / "input.h5"
KEEP = 4
PROBES = 8
EPS = 1e-3
LAMBDA = 0.1


def _run(tmp_path, bundle, name, args):
    binary = find_binary("im.csem", "PETGEM_IM_CSEM")
    if binary is None:
        pytest.skip("im.csem binary not found (set PETGEM_IM_CSEM or build build/im.csem)")
    if not BUNDLE.exists():
        pytest.skip(f"{BUNDLE} not present - run `bash tests/im/build_bundle.sh` first")
    proc = run_kernel(binary, ["-input_filename", str(bundle), "-output_dir", str(tmp_path), "-output_filename", name,
                               "-im_data_components", "Ex", "-im_lambda", str(LAMBDA), "-im_snapshot_interval", "0",
                               *args, *DIRECT_SOLVER], 2)
    assert proc.returncode == 0, f"im.csem failed ({name}):\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    return proc, tmp_path / f"{name}.h5"


def _complex(a):
    a = np.asarray(a)
    return a[..., 0] + 1j * a[..., 1] if a.shape[-1] == 2 else a


@pytest.mark.e2e
def test_precond_diagonal(tmp_path, h5py_mod):
    bundle = tmp_path / "few.h5"
    shutil.copy(BUNDLE, bundle)
    with h5py_mod.File(str(bundle), "r+") as f:
        obs = np.asarray(f["observed/Ex"])
        level = float(f["observed"].attrs["error_level"])
        few = obs.copy()
        few[:, KEEP:] = np.nan
        f["observed/Ex"][...] = few
    obs = obs[:, :KEEP]
    num_data = 2 * obs.size

    proc, out = _run(tmp_path, bundle, "precond", ["-im_max_iter", "2", "-im_precond_probes", str(PROBES)])
    assert re.search(rf"L-BFGS H0\s+= \(D \+ 2 lambda/N\)\^-0\.5, D from {PROBES} probes, starting model", proc.stdout)
    m = re.search(r"L-BFGS H0 solves\s+= (\d+) \(1 estimates\)", proc.stdout)
    assert m and int(m.group(1)) == 2 * (1 + PROBES)
    with h5py_mod.File(str(out), "r") as f:
        diag = np.asarray(f["hessian_diagonal"])[:, 0]
        rms0 = float(np.asarray(f["rms_history"])[0, 0])
        rms_pre = float(np.ravel(f.attrs["rms_predicted"])[0])
    assert rms_pre < rms0

    weights = 1.0 / (level * np.abs(obs))
    for cell in np.argsort(diag)[-2:]:
        pred = {}
        for sign in (1, -1):
            restart = tmp_path / f"x_{cell}_{sign}.h5"
            shutil.copy(out, restart)
            with h5py_mod.File(str(restart), "r+") as f:
                x = np.zeros(f["log_perturbation"].shape)
                x[cell, 0] = sign * EPS
                f["log_perturbation"][...] = x
            _, fd_out = _run(tmp_path, bundle, f"fd_{cell}_{sign}", ["-im_restart", str(restart), "-im_max_iter", "0"])
            with h5py_mod.File(str(fd_out), "r") as f:
                pred[sign] = _complex(f["predicted_Ex"]).reshape(2, -1)[:, :KEEP]
        jac = (pred[1] - pred[-1]) / (2 * EPS)
        expected = 2.0 * np.sum(weights ** 2 * np.abs(jac) ** 2) / num_data
        assert diag[cell] == pytest.approx(expected, rel=1e-4), f"cell {cell}"
