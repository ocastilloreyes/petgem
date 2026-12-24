"""MT inversion (im.mt) on a layered earth with an analytic 1D response.

The observed data of both bundles are the impedance and tipper of the 1D
model (100 ohm-m over 10 ohm-m below z = -600 m) at five surface receivers,
1 and 10 Hz, PETGEM frame (make_case.py), with /Zxy_error and /Zyx_error.

  * input_1d.h5 starts from the 1D model: with -im_max_iter 0 the predicted
    Zxy, Zyx match the analytic values (order 2; rho_a 0.2 %, phase 0.25 deg),
    Zxx, Zyy and T vanish, and rms_predicted equals the RMS of the predicted
    data with the standard errors of the error model (8 % Zxy/Zyx errors,
    5 % sqrt(|Zxy Zyx|) and 0.02 floors).
  * input_block.h5 adds a 20 ohm-m block: the gradient check of the
    impedance and of the tipper (both polarizations, order 1, 2 ranks), of
    Zxy with the tipper (3 ranks) and of Zxy, Zyx with -im_anisotropy vti
    has a small error that falls as the square of the step, and one L-BFGS iteration lowers the RMS. The
    gradient in X that L-BFGS receives matches the central differences of
    the objective. With -im_huber the gradient check of the Huber misfit has
    a small error and a derivative that differs from the L2 one. With 64
    probes (40 real data per frequency) the hessian_diagonal of
    -im_precond_probes matches 2 sum W^2 |dd/dX_i|^2 / Ndata at the two most
    sensitive cells, the derivatives from central differences of the
    predicted data at the -im_restart models X = +-eps e_i, and one
    preconditioned L-BFGS iteration lowers the RMS.
  * -im_jacobian on input_block.h5: 2 adjoint solves per site and frequency
    for the impedance, 3 with the tipper; J matches the adjoint gradient of
    the probe sources (1e-10) and J v the central differences of the
    weighted predicted data (error ~ eps^2), isotropic and VTI. J and the
    sensitivity of 1 and 3 ranks agree, the sensitivity is sum |J|^2, and a
    memory limit below the estimate stops the run before the solves.
  * -im_posterior on input_block.h5: the randomized eigendecomposition
    matches the dense one (-im_posterior_check) to round-off at full rank
    (impedance with -im_posterior_tol 1e-8, VTI with lambda_a) and within the
    truncation at the default tolerance; the posterior standard deviation is
    at most the prior one and 0 at the fixed cells, the prior one is the same
    for rho_h and rho_v; eigenvalues, standard deviations and point-spread
    functions of 1 and 3 ranks agree; a point-spread point in a fixed cell
    and -im_lambda 0 stop the run before the solves.

``build_bundle.sh`` builds tests/im_mt/input_1d.h5 and input_block.h5.
"""
import shutil

import numpy as np
import pytest

from fmcsem_testlib import DIRECT_SOLVER, REPO_ROOT, find_binary, run_kernel

pytestmark = pytest.mark.slow

CASE = REPO_ROOT / "tests" / "im_mt"
COMPONENTS = ("Zxx", "Zxy", "Zyx", "Zyy", "Tzx", "Tzy")
FLOOR_Z, FLOOR_T = 0.05, 0.02
STEPS = (1e-2, 1e-3, 1e-4)
REL_ERROR_MAX = 1e-6


def _run(tmp_path, bundle, name, args, nprocs=2):
    binary = find_binary("im.mt", "PETGEM_IM_MT")
    if binary is None:
        pytest.skip("im.mt binary not found (set PETGEM_IM_MT or build build/im.mt)")
    path = CASE / bundle
    if not path.exists():
        pytest.skip(f"{path} not present - run `bash tests/im_mt/build_bundle.sh` first")
    proc = run_kernel(binary, ["-input_filename", str(path), "-output_dir", str(tmp_path), "-output_filename", name,
                               *args, *DIRECT_SOLVER], nprocs)
    assert proc.returncode == 0, f"im.mt failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    out = tmp_path / f"{name}.h5"
    assert out.exists(), "no im.mt output produced"
    return proc, out


def _complex(a):
    a = np.asarray(a)
    return a[..., 0] + 1j * a[..., 1]


def _observed(h5py, bundle):
    with h5py.File(str(CASE / bundle), "r") as f:
        obs = {name: np.asarray(f["observed"][name]) for name in COMPONENTS}
        err = {name: np.asarray(f["observed"][f"{name}_error"]) for name in ("Zxy", "Zyx")}
    return obs, err


@pytest.mark.e2e
def test_layered_forward(tmp_path, h5py_mod):
    proc, out = _run(tmp_path, "input_1d.h5", "fwd", ["-order", "2", "-im_max_iter", "0",
                                                      "-im_mt_components", ",".join(COMPONENTS)])
    assert "Polarizations" in proc.stdout and "Gamma_2..Gamma_6" in proc.stdout
    obs, err = _observed(h5py_mod, "input_1d.h5")
    with h5py_mod.File(str(out), "r") as f:
        sim = f.attrs["simulation_type"]
        assert (sim.decode() if isinstance(sim, bytes) else str(sim)) == "im.mt"
        pre = {name: _complex(f[f"predicted_{name}"]) for name in COMPONENTS}
        rms_pre = float(np.ravel(f.attrs["rms_predicted"])[0])
        floors = (float(np.ravel(f.attrs["error_floor_z"])[0]), float(np.ravel(f.attrs["error_floor_t"])[0]))
        assert "error_level" not in f.attrs
    assert floors == (FLOOR_Z, FLOOR_T)

    for name in ("Zxy", "Zyx"):
        ratio = pre[name] / obs[name]
        assert np.all(np.abs(np.abs(ratio) ** 2 - 1.0) < 2e-3), f"rho_a of {name}: {np.abs(ratio) ** 2}"
        assert np.all(np.abs(np.degrees(np.angle(ratio))) < 0.25), f"phase of {name}: {np.degrees(np.angle(ratio))}"
    scale = np.abs(obs["Zxy"])
    for name in ("Zxx", "Zyy"):
        assert np.all(np.abs(pre[name]) / scale < 5e-3), f"|{name}/Zxy| too large"
    for name in ("Tzx", "Tzy"):
        assert np.all(np.abs(pre[name]) < 2e-3), f"|{name}| too large"

    ref = np.sqrt(np.abs(obs["Zxy"] * obs["Zyx"]))
    std = {name: FLOOR_Z * ref for name in ("Zxx", "Zyy")}
    std.update({name: np.maximum(err[name], FLOOR_Z * ref) for name in ("Zxy", "Zyx")})
    std.update({name: np.full(ref.shape, FLOOR_T) for name in ("Tzx", "Tzy")})
    misfit = sum(np.sum(np.abs((obs[name] - pre[name]) / std[name]) ** 2) for name in COMPONENTS)
    rms = np.sqrt(misfit / (2 * len(COMPONENTS) * ref.size))
    assert rms == pytest.approx(rms_pre, rel=1e-8)


@pytest.mark.e2e
@pytest.mark.parametrize("components, extra, nprocs",
                         [("Zxx,Zxy,Zyx,Zyy", [], 2),
                          ("Tzx,Tzy", ["-im_mt_core_box", "-700,700,-700,700,-1500,0"], 2),
                          ("Zxy,Tzx,Tzy", [], 3),
                          ("Zxy,Zyx", ["-im_anisotropy", "vti"], 2)],
                         ids=["impedance", "tipper", "mixed_np3", "vti"])
def test_gradient_check(components, extra, nprocs, tmp_path, h5py_mod):
    _, out = _run(tmp_path, "input_block.h5", "gc", ["-order", "1", "-im_gradient_check", "-im_mt_components", components,
                                                     "-im_gradient_check_eps", ",".join(str(eps) for eps in STEPS), *extra],
                  nprocs)
    with h5py_mod.File(str(out), "r") as f:
        eps = np.asarray(f["gradient_check_eps"])[:, 0]
        fd = np.asarray(f["gradient_check_fd"])[:, 0]
        adjoint = np.asarray(f["gradient_check_adjoint"])[:, 0]
        assert str(f.attrs["data_components"].decode() if isinstance(f.attrs["data_components"], bytes)
                   else f.attrs["data_components"]) == components

    np.testing.assert_allclose(eps, STEPS)
    assert np.all(np.abs(adjoint) > 0.0)
    error = np.abs(fd - adjoint) / np.abs(adjoint)
    assert error[-1] < REL_ERROR_MAX, f"{components}: relative error {error}"
    # central differences: error ~ eps^2 while truncation dominates
    assert error[0] / error[1] > 50.0, f"{components}: relative error {error} does not fall as eps^2"


@pytest.mark.e2e
def test_objective_gradient_check(tmp_path, h5py_mod):
    _, out = _run(tmp_path, "input_block.h5", "gco", ["-order", "1", "-im_gradient_check",
                                                      "-im_mt_components", "Zxy,Zyx", "-im_mt_core_box", "-700,700,-700,700,-1500,0",
                                                      "-im_gradient_check_eps", ",".join(str(eps) for eps in STEPS)])
    with h5py_mod.File(str(out), "r") as f:
        fd = np.asarray(f["gradient_check_objective_fd"])[:, 0]
        grad = np.asarray(f["gradient_check_objective_gradient"])[:, 0]

    assert np.all(np.abs(grad) > 0.0)
    error = np.abs(fd - grad) / np.abs(grad)
    assert error[-1] < REL_ERROR_MAX, f"relative error {error}"
    assert error[0] / error[1] > 50.0, f"relative error {error} does not fall as eps^2"


@pytest.mark.e2e
def test_huber_gradient_check(tmp_path, h5py_mod):
    args = ["-order", "1", "-im_gradient_check", "-im_mt_components", "Zxy,Zyx,Tzx,Tzy",
            "-im_gradient_check_eps", ",".join(str(eps) for eps in STEPS)]
    _, out_l2 = _run(tmp_path, "input_block.h5", "gc_l2", args)
    proc, out = _run(tmp_path, "input_block.h5", "gc_huber", [*args, "-im_huber", "0.1"])
    assert "Huber, threshold 0.1 data errors" in proc.stdout
    with h5py_mod.File(str(out_l2), "r") as f:
        adj_l2 = np.asarray(f["gradient_check_adjoint"])[:, 0]
    with h5py_mod.File(str(out), "r") as f:
        fd = np.asarray(f["gradient_check_fd"])[:, 0]
        adjoint = np.asarray(f["gradient_check_adjoint"])[:, 0]

    error = np.abs(fd - adjoint) / np.abs(adjoint)
    assert error[-1] < REL_ERROR_MAX, f"relative error {error}"
    assert abs(adjoint[0] - adj_l2[0]) > 1e-3 * abs(adj_l2[0]), "no datum above the Huber threshold"


@pytest.mark.e2e
def test_one_iteration(tmp_path, h5py_mod):
    _, out = _run(tmp_path, "input_block.h5", "it1", ["-order", "1", "-im_max_iter", "1", "-im_lbfgs_memory", "2",
                                                      "-im_lambda", "0.1", "-im_mt_components", "Zxy,Zyx,Tzx,Tzy"])
    with h5py_mod.File(str(out), "r") as f:
        rms = np.asarray(f["rms_history"])[:, 0]
        names = f.attrs["data_components"]
        names = names.decode() if isinstance(names, bytes) else str(names)
        pre = np.asarray(f["predicted_Tzx"])
        assert "predicted_Zxx" not in f
    assert names == "Zxy,Zyx,Tzx,Tzy"
    assert pre.shape == (2, 5, 2)
    assert rms[-1] < rms[0]


@pytest.mark.e2e
def test_precond_diagonal(tmp_path, h5py_mod):
    comps, eps = ("Zxy", "Zyx", "Tzx", "Tzy"), 1e-3
    common = ["-order", "1", "-im_lambda", "0.1", "-im_mt_components", ",".join(comps)]
    proc, out = _run(tmp_path, "input_block.h5", "precond",
                     [*common, "-im_max_iter", "1", "-im_lbfgs_memory", "2", "-im_precond_probes", "64"])
    assert "D from 64 probes" in proc.stdout
    obs, err = _observed(h5py_mod, "input_block.h5")
    ref = np.sqrt(np.abs(obs["Zxy"] * obs["Zyx"]))
    std = {name: np.maximum(err[name], FLOOR_Z * ref) for name in ("Zxy", "Zyx")}
    std.update({name: np.full(ref.shape, FLOOR_T) for name in ("Tzx", "Tzy")})
    num_data = 2 * len(comps) * ref.size
    with h5py_mod.File(str(out), "r") as f:
        diag = np.asarray(f["hessian_diagonal"])[:, 0]
        rms = np.asarray(f["rms_history"])[:, 0]
    assert rms[-1] < rms[0]

    for cell in np.argsort(diag)[-2:]:
        pred = {}
        for sign in (1, -1):
            restart = tmp_path / f"x_{cell}_{sign}.h5"
            shutil.copy(out, restart)
            with h5py_mod.File(str(restart), "r+") as f:
                x = np.zeros(f["log_perturbation"].shape)
                x[cell, 0] = sign * eps
                f["log_perturbation"][...] = x
            _, fd_out = _run(tmp_path, "input_block.h5", f"fd_{cell}_{sign}",
                             [*common, "-im_restart", str(restart), "-im_max_iter", "0"])
            with h5py_mod.File(str(fd_out), "r") as f:
                pred[sign] = {name: _complex(f[f"predicted_{name}"]) for name in comps}
        expected = 2.0 * sum(np.sum(np.abs((pred[1][n] - pred[-1][n]) / (2 * eps) / std[n]) ** 2) for n in comps) / num_data
        assert diag[cell] == pytest.approx(expected, rel=1e-4), f"cell {cell}"


JAC_STEPS = (1e-2, 1e-3)
NUM_SITES, NUM_FREQS = 5, 2


@pytest.mark.e2e
@pytest.mark.parametrize("components, extra, nprocs, per_site",
                         [("Zxx,Zxy,Zyx,Zyy", [], 2, 2),
                          ("Zxy,Zyx,Tzx,Tzy", [], 3, 3),
                          ("Zxy,Zyx", ["-im_anisotropy", "vti"], 2, 2)],
                         ids=["impedance", "tipper_np3", "vti"])
def test_jacobian_check(components, extra, nprocs, per_site, tmp_path, h5py_mod):
    proc, out = _run(tmp_path, "input_block.h5", "jac", ["-order", "1", "-im_jacobian", "-im_jacobian_check",
                                                         "-im_mt_components", components,
                                                         "-im_gradient_check_eps", ",".join(str(e) for e in JAC_STEPS), *extra],
                     nprocs)
    assert "Jacobian check" in proc.stdout
    with h5py_mod.File(str(out), "r") as f:
        adjoint_error = float(np.ravel(f.attrs["jacobian_check_adjoint_error"])[0])
        solves = int(np.ravel(f.attrs["jacobian_adjoint_solves"])[0])
        error = np.asarray(f["jacobian_check_fd_error"])[:, 0]
        sens = np.asarray(f["sensitivity"])[..., 0]
    assert adjoint_error < 1e-10, f"{components}: J against the adjoint gradient {adjoint_error:.3e}"
    assert solves == per_site * NUM_SITES * NUM_FREQS
    assert error[-1] < REL_ERROR_MAX, f"{components}: J v against central differences {error}"
    assert error[0] / error[-1] > 50.0, f"{components}: relative error {error} does not fall as eps^2"
    assert np.all(sens >= 0.0) and sens.max() > 0.0


@pytest.mark.e2e
def test_jacobian_partition(tmp_path, h5py_mod):
    args = ["-order", "1", "-im_jacobian", "-im_jacobian_write", "-im_mt_components", ",".join(COMPONENTS),
            "-im_posterior", "-im_posterior_psf", PSF_POINTS]
    _, out1 = _run(tmp_path, "input_block.h5", "jac1", [*args, "-im_jacobian_batch", "7"], 1)
    _, out3 = _run(tmp_path, "input_block.h5", "jac3", args, 3)
    jac, sens, post = {}, {}, {}
    for n, out in ((1, out1), (3, out3)):
        with h5py_mod.File(str(out), "r") as f:
            jac[n] = _complex(f["jacobian"])
            sens[n] = np.asarray(f["sensitivity"])[:, 0]
            post[n] = {name: _cell_values(f, name) for name in ("posterior_eigenvalues", "posterior_std", "posterior_psf")}
    assert jac[1].shape[1] == len(COMPONENTS) * NUM_FREQS * NUM_SITES
    np.testing.assert_allclose(jac[3], jac[1], rtol=0.0, atol=1e-10 * np.abs(jac[1]).max())
    np.testing.assert_allclose(sens[3], sens[1], rtol=0.0, atol=1e-10 * sens[1].max())
    np.testing.assert_allclose(np.sum(np.abs(jac[1]) ** 2, axis=1), sens[1], rtol=1e-12, atol=0.0)
    for name, a in post[1].items():
        np.testing.assert_allclose(post[3][name], a, rtol=0.0, atol=1e-9 * np.abs(a).max(), err_msg=name)


PSF_POINTS = "0,0,-500,200,100,-300"


def _cell_values(f, name):
    """Real part of a posterior dataset, one row per cell (or per eigenvalue)."""
    a = np.asarray(f[name])[..., 0]
    return a.reshape(a.shape[0], -1)


@pytest.mark.e2e
@pytest.mark.parametrize("components, extra, bounds",
                         [("Zxx,Zxy,Zyx,Zyy", [], (1e-5, 1e-3, 1e-2)),
                          ("Zxx,Zxy,Zyx,Zyy", ["-im_posterior_tol", "1e-8"], (1e-12, 1e-12, 1e-10)),
                          ("Zxy,Zyx", ["-im_anisotropy", "vti", "-im_lambda_anisotropy", "1"], (1e-12, 1e-12, 1e-10))],
                         ids=["impedance", "full_rank", "vti"])
def test_posterior_check(components, extra, bounds, tmp_path, h5py_mod):
    proc, out = _run(tmp_path, "input_block.h5", "post",
                     ["-order", "1", "-im_jacobian", "-im_mt_components", components, "-im_posterior", "-im_posterior_check",
                      "-im_posterior_modes", "2", "-im_posterior_psf", PSF_POINTS, *extra])
    assert "Posterior check" in proc.stdout
    with h5py_mod.File(str(out), "r") as f:
        error = [float(np.ravel(f.attrs[f"posterior_check_{k}_error"])[0]) for k in ("eigenvalue", "std", "psf")]
        rank = int(np.ravel(f.attrs["posterior_rank"])[0])
        rank_limit = int(np.ravel(f.attrs["posterior_rank_limit"])[0])
        converged = int(np.ravel(f.attrs["posterior_converged"])[0])
        theta = _cell_values(f, "posterior_eigenvalues")[:, 0]
        prior, post = _cell_values(f, "prior_std"), _cell_values(f, "posterior_std")
        psf, modes = _cell_values(f, "posterior_psf"), _cell_values(f, "posterior_modes")
        cells = np.asarray(f["posterior_psf_cells"]).ravel()
    nc = prior.shape[1]
    num_rows = 2 * len(components.split(",")) * NUM_SITES * NUM_FREQS
    assert all(e < b for e, b in zip(error, bounds)), f"{components}: check errors {error}"
    assert converged == 1 and rank == theta.size <= num_rows
    assert rank_limit == num_rows, "-im_posterior_rank 0: the memory limit leaves room for every row"
    if bounds[0] < 1e-10:
        assert rank == num_rows
    assert np.all(np.diff(theta) <= 0.0) and theta[-1] > 0.0
    free = prior[:, 0] > 0.0
    assert np.all(post <= prior * (1.0 + 1e-12)) and np.all(post[~free] == 0.0)
    assert (post[free] / prior[free]).min() < 0.5
    assert psf.shape[1] == nc * nc * 2 and modes.shape[1] == nc * 2 and np.all(free[cells])
    if nc == 2:
        np.testing.assert_allclose(prior[:, 1], prior[:, 0], rtol=1e-12)


@pytest.mark.e2e
@pytest.mark.parametrize("args, message",
                         [(["-im_posterior_psf", "1000,0,-300"], "-im_posterior_psf point 1 (1000., 0., -300.) lies in a fixed cell"),
                          (["-im_lambda", "0"], "-im_posterior needs -im_lambda > 0")],
                         ids=["fixed_cell", "lambda_0"])
def test_posterior_input_errors(args, message, tmp_path):
    binary = find_binary("im.mt", "PETGEM_IM_MT")
    if binary is None:
        pytest.skip("im.mt binary not found (set PETGEM_IM_MT or build build/im.mt)")
    proc = run_kernel(binary, ["-input_filename", str(CASE / "input_block.h5"), "-output_dir", str(tmp_path),
                               "-output_filename", "err", "-order", "1", "-im_jacobian", "-im_posterior", *args,
                               *DIRECT_SOLVER], 2)
    assert proc.returncode != 0
    assert message in proc.stdout + proc.stderr
    assert "Adjoint solves" not in proc.stdout, "the run must stop before the solves"


@pytest.mark.e2e
def test_jacobian_memory_limit(tmp_path):
    binary = find_binary("im.mt", "PETGEM_IM_MT")
    if binary is None:
        pytest.skip("im.mt binary not found (set PETGEM_IM_MT or build build/im.mt)")
    proc = run_kernel(binary, ["-input_filename", str(CASE / "input_block.h5"), "-output_dir", str(tmp_path),
                               "-output_filename", "mem", "-order", "1", "-im_jacobian", "-im_jacobian_memory", "0.001",
                               *DIRECT_SOLVER], 2)
    assert proc.returncode != 0
    assert "above -im_jacobian_memory 0.001 GiB" in proc.stdout + proc.stderr
    assert "Adjoint solves" not in proc.stdout, "the run must stop before the solves"
