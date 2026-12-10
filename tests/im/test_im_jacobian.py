"""Jacobian of im.csem (-im_jacobian) on the reduced im_csem_block bundle.

Ex jointly with Zxy = Ex/Hy: the adjoint sources of every receiver span Ex
and Hy, so one frequency needs 2 adjoint solves per receiver; J matches the
adjoint gradient of the probe sources (1e-10) and J v the central differences
of the weighted predicted data, with an error that falls as the square of the
step until the rounding of the data differences. The sensitivity is positive
at every free cell and 0 at the fixed cells, and its VTU is written. With
-im_posterior and -im_posterior_rank 32 the posterior standard deviation is
at most the prior one, 0 at the fixed cells and positive at the free cells.

Same run settings as test_im_reduced.py: order 1, 1 and 10 Hz, MUMPS, 2 ranks.
``build_bundle.sh`` builds tests/im/input.h5.
"""
import numpy as np
import pytest

from fmcsem_testlib import DIRECT_SOLVER, REPO_ROOT, find_binary, run_kernel

pytestmark = pytest.mark.slow

BUNDLE = REPO_ROOT / "tests" / "im" / "input.h5"
STEPS = (1e-1, 1e-2, 1e-3)
REL_ERROR_MAX = 1e-6


@pytest.mark.e2e
def test_jacobian_check(tmp_path, h5py_mod):
    binary = find_binary("im.csem", "PETGEM_IM_CSEM")
    if binary is None:
        pytest.skip("im.csem binary not found (set PETGEM_IM_CSEM or build build/im.csem)")
    if not BUNDLE.exists():
        pytest.skip(f"{BUNDLE} not present - run `bash tests/im/build_bundle.sh` first")
    proc = run_kernel(binary, ["-input_filename", str(BUNDLE), "-output_dir", str(tmp_path), "-output_filename", "jac",
                               "-im_data_components", "Ex,Zxy", "-im_jacobian", "-im_jacobian_check",
                               "-im_gradient_check_eps", ",".join(str(e) for e in STEPS), "-im_posterior",
                               "-im_posterior_rank", "32", *DIRECT_SOLVER], 2)
    assert proc.returncode == 0, f"im.csem failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    assert (tmp_path / "jac_sensitivity.pvtu").exists()
    with h5py_mod.File(str(tmp_path / "jac.h5"), "r") as f:
        adjoint_error = float(np.ravel(f.attrs["jacobian_check_adjoint_error"])[0])
        solves = int(np.ravel(f.attrs["jacobian_adjoint_solves"])[0])
        error = np.asarray(f["jacobian_check_fd_error"])[:, 0]
        sens = np.asarray(f["sensitivity"])[:, 0]
        num_freqs, num_receivers = np.asarray(f["predicted_Ex"]).shape[:2]
        prior = np.asarray(f["prior_std"])[:, 0]
        post = np.asarray(f["posterior_std"])[:, 0]
        rank = int(np.ravel(f.attrs["posterior_rank"])[0])
    with h5py_mod.File(str(BUNDLE), "r") as f:
        model = np.asarray(f["topologies/petgem_mesh/dms/petgem_mesh/vecs/model_data/model_data"])[:, 0].reshape(-1, 4)
        fixed = np.isin(model[:, 3].astype(int), np.asarray(f["im_meta/fixed_materials"]))

    assert adjoint_error < 1e-10, f"J against the adjoint gradient {adjoint_error:.3e}"
    assert solves == 2 * num_freqs * num_receivers
    # truncation ~ eps^2 dominates the two larger steps; rounding of the data differences limits the smallest
    assert error.min() < REL_ERROR_MAX, f"J v against central differences {error}"
    assert error[0] / error[1] > 50.0, f"relative error {error} does not fall as eps^2"
    assert np.all(sens[fixed] == 0.0)
    assert np.all(sens[~fixed] > 0.0)
    assert 0 < rank <= 32
    assert np.all(prior[fixed] == 0.0) and np.all(post[fixed] == 0.0)
    assert np.all(post[~fixed] > 0.0) and np.all(post <= prior * (1.0 + 1e-12))
