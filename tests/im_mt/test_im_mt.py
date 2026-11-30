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
    impedance and of the tipper (both polarizations, order 1, 2 ranks) and
    of Zxy with the tipper (3 ranks) has a small error that falls as the
    square of the step, and one L-BFGS iteration lowers the RMS. The
    gradient in X that L-BFGS receives matches the central differences of
    the objective.

``build_bundle.sh`` builds tests/im_mt/input_1d.h5 and input_block.h5.
"""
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
                               "-mt_1d_equation", "h", *args, *DIRECT_SOLVER], nprocs)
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
                          ("Zxy,Tzx,Tzy", [], 3)],
                         ids=["impedance", "tipper", "mixed_np3"])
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
