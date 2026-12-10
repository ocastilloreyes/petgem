"""VTI model of im.csem (-im_anisotropy vti) on the reduced im_csem_block bundle.

The bundle copy has sigma_z = sigma_x / 2 in the cells below the air (rho_v = 2 rho_h).

  * The gradient check, with log(rho_h) and log(rho_v) perturbed along
    different directions and -im_lambda_anisotropy 1, has a small error that
    falls as the square of the step, for the data misfit and the objective.
  * -im_anisotropy iso stops on the anisotropic starting model.
  * Two L-BFGS iterations with -im_precond_probes 4 (2x2 cell blocks of H0) lower the RMS, keep
    sigma_x = sigma_y and the fixed cells, change rho_h and rho_v / rho_h on
    the free cells, and write log_perturbation and hessian_diagonal with 2
    values per cell and rho_v in the VTU snapshot. -im_restart from that
    output with -im_max_iter 0 on 3 ranks reproduces its predicted RMS; an
    isotropic restart from it stops.

Same run settings as test_im_components.py: order 1, 1 and 10 Hz, MUMPS, 2 ranks.
"""
import shutil

import numpy as np
import pytest

from fmcsem_testlib import DIRECT_SOLVER, REPO_ROOT, find_binary, run_kernel

pytestmark = pytest.mark.slow

BUNDLE = REPO_ROOT / "tests" / "im" / "input.h5"
MODEL = "topologies/petgem_mesh/dms/petgem_mesh/vecs/model_data/model_data"
STEPS = (1e-2, 1e-3)
REL_ERROR_MAX = 1e-6
VTI = ["-im_anisotropy", "vti"]


def _run(tmp_path, bundle, name, args, nprocs=2):
    binary = find_binary("im.csem", "PETGEM_IM_CSEM")
    if binary is None:
        pytest.skip("im.csem binary not found (set PETGEM_IM_CSEM or build build/im.csem)")
    if not BUNDLE.exists():
        pytest.skip(f"{BUNDLE} not present - run `bash tests/im/build_bundle.sh` first")
    return run_kernel(binary, ["-input_filename", str(bundle), "-output_dir", str(tmp_path), "-output_filename", name,
                               "-im_data_components", "Ex", "-im_lambda", "0.1", *args, *DIRECT_SOLVER], nprocs)


def _ok(proc, name):
    assert proc.returncode == 0, f"im.csem failed ({name}):\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"


@pytest.fixture(scope="module")
def vti_bundle(tmp_path_factory, h5py_mod):
    """Bundle copy with rho_v = 2 rho_h below the air; returns (path, sigma, fixed)."""
    path = tmp_path_factory.mktemp("vti") / "vti.h5"
    shutil.copy(BUNDLE, path)
    with h5py_mod.File(str(path), "r+") as f:
        data = np.asarray(f[MODEL])
        cells = data[:, 0].reshape(-1, 4)
        earth = cells[:, 0] > 1e-6
        cells[earth, 2] = 0.5 * cells[earth, 0]
        data[:, 0] = cells.ravel()
        f[MODEL][...] = data
        fixed = np.isin(cells[:, 3].astype(int), np.asarray(f["im_meta/fixed_materials"]))
    return path, cells[:, :3], fixed


@pytest.mark.e2e
def test_vti_gradient_check(vti_bundle, tmp_path, h5py_mod):
    bundle, _, _ = vti_bundle
    proc = _run(tmp_path, bundle, "gc", [*VTI, "-im_lambda_anisotropy", "1", "-im_gradient_check",
                                         "-im_gradient_check_eps", ",".join(str(eps) for eps in STEPS)])
    _ok(proc, "gradient check")
    with h5py_mod.File(str(tmp_path / "gc.h5"), "r") as f:
        fd = np.asarray(f["gradient_check_fd"])[:, 0]
        adjoint = np.asarray(f["gradient_check_adjoint"])[:, 0]
        fd_obj = np.asarray(f["gradient_check_objective_fd"])[:, 0]
        grad_obj = np.asarray(f["gradient_check_objective_gradient"])[:, 0]

    for name, a, b in (("data misfit", fd, adjoint), ("objective", fd_obj, grad_obj)):
        error = np.abs(a - b) / np.abs(b)
        assert error[-1] < REL_ERROR_MAX, f"{name}: relative error {error}"
        assert error[0] / error[-1] > 50.0, f"{name}: relative error {error} does not fall as eps^2"


@pytest.mark.e2e
def test_iso_rejects_anisotropic_start(vti_bundle, tmp_path):
    bundle, _, _ = vti_bundle
    proc = _run(tmp_path, bundle, "iso", ["-im_max_iter", "0"])
    assert proc.returncode != 0
    assert "use -im_anisotropy vti" in proc.stdout + proc.stderr


@pytest.mark.e2e
def test_vti_inversion_restart(vti_bundle, tmp_path, h5py_mod):
    bundle, sigma0, fixed = vti_bundle
    proc = _run(tmp_path, bundle, "vti", [*VTI, "-im_lambda_anisotropy", "0.1", "-im_max_iter", "2",
                                          "-im_precond_probes", "4", "-im_snapshot_interval", "1"])
    _ok(proc, "vti")
    assert "(B + 2 (lambda I + lambda_a A)/N)^-0.5 per cell" in proc.stdout
    out = tmp_path / "vti.h5"
    with h5py_mod.File(str(out), "r") as f:
        x = np.asarray(f["log_perturbation"])
        diag = np.asarray(f["hessian_diagonal"])
        sigma = np.asarray(f["conductivity"])[:, 0].reshape(-1, 3)
        rms0 = float(np.asarray(f["rms_history"])[0, 0])
        rms_pre = float(np.ravel(f.attrs["rms_predicted"])[0])
        aniso = f.attrs["anisotropy"]
        lambda_a = float(np.ravel(f.attrs["lambda_anisotropy"])[0])

    n = sigma0.shape[0]
    assert (aniso.decode() if isinstance(aniso, bytes) else str(aniso)) == "vti"
    assert lambda_a == 0.1
    assert x.shape == (n, 2, 2) and diag.shape == (n, 2, 2)
    assert np.all(diag[..., 0] >= 0.0) and np.all(diag[fixed, :, 0] == 0.0)
    assert diag[~fixed, 0, 0].max() > 0.0 and diag[~fixed, 1, 0].max() > 0.0
    assert rms_pre < rms0
    np.testing.assert_array_equal(sigma[:, 0], sigma[:, 1])
    np.testing.assert_allclose(sigma[fixed], sigma0[fixed], rtol=1e-14)
    d_h = np.log(sigma0[~fixed, 0] / sigma[~fixed, 0])
    d_ratio = np.log((sigma[~fixed, 0] / sigma[~fixed, 2]) / (sigma0[~fixed, 0] / sigma0[~fixed, 2]))
    assert np.abs(d_h).max() > 1e-3 and np.abs(d_ratio).max() > 1e-3
    pvtu = sorted((tmp_path / "snapshots").glob("*.pvtu"))
    assert pvtu and 'Name="rho_v"' in pvtu[-1].read_text()

    restart = _run(tmp_path, bundle, "restart", [*VTI, "-im_restart", str(out), "-im_max_iter", "0",
                                                 "-im_snapshot_interval", "0"], 3)
    _ok(restart, "restart")
    with h5py_mod.File(str(tmp_path / "restart.h5"), "r") as f:
        assert float(np.asarray(f["rms_history"])[0, 0]) == pytest.approx(rms_pre, rel=1e-8)
        np.testing.assert_allclose(np.asarray(f["log_perturbation"]), x, rtol=0.0, atol=1e-14 * np.abs(x).max())

    iso = _run(tmp_path, BUNDLE, "iso_restart", ["-im_restart", str(out), "-im_max_iter", "0"])
    assert iso.returncode != 0
    assert "(-im_anisotropy)" in iso.stdout + iso.stderr
