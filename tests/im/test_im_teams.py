"""Inversion with -petgem_teams > 1 against one team.

  * im.csem on tests/im/input.h5 (1 and 10 Hz): 2 teams of 2 ranks against
    1 team of 2 ranks, two L-BFGS iterations.
  * im.mt on tests/im_mt/input_block.h5 (1 and 10 Hz): 3 teams of 1 rank,
    one of them without tasks, against 1 rank, one L-BFGS iteration.
  * Both: the same RMS and gradient-norm histories, model and predicted data
    to rounding, the same number of solves and the "Teams" report.
  * im.mt with -im_precond_probes 64, isotropic and VTI: the same
    hessian_diagonal and histories.
  * im.csem -im_gradient_check: the same central differences and adjoint
    derivatives (2 teams of 2 ranks against 2 ranks).
  * im.mt -im_jacobian with the check, the matrix and the posterior: the same
    J, sensitivity, predicted data, solve count, check errors and posterior
    (3 teams of 1 rank against 1 rank).
  * The inversions, the probes and the Jacobian also with -petgem_team_schedule
    dynamic.
  * fm.csem with 2 teams stops with an error.
  * -petgem_teams auto: 2 teams of 2 ranks for im.csem (2 frequencies, the
    bundle from -options_file), 1 team for im.mt on 3 ranks, both against
    one team; -petgem_team_min_ranks 3 gives 1 team on 4 ranks; without
    -input_filename or with an unreadable bundle it stops.
"""
import re

import numpy as np
import pytest

from fmcsem_testlib import DIRECT_SOLVER, REPO_ROOT, find_binary, run_kernel

pytestmark = pytest.mark.slow

CSEM_BUNDLE = REPO_ROOT / "tests" / "im" / "input.h5"
MT_BUNDLE = REPO_ROOT / "tests" / "im_mt" / "input_block.h5"
RTOL = 1e-8
DATASETS = ("rms_history", "grad_norm_history", "log_perturbation", "conductivity")
SCHEDULES = pytest.mark.parametrize("schedule", ["static", "dynamic"])


def _binary(kernel, env):
    binary = find_binary(kernel, env)
    if binary is None:
        pytest.skip(f"{kernel} binary not found (set {env} or build build/{kernel})")
    return binary


def _run(binary, bundle, tmp_path, name, args, nprocs):
    if not bundle.exists():
        pytest.skip(f"{bundle} not present - run its build_bundle.sh first")
    return run_kernel(binary, ["-input_filename", str(bundle), "-output_dir", str(tmp_path), "-output_filename", name,
                               *args, *DIRECT_SOLVER], nprocs)


def _solves(stdout):
    m = re.search(r"Linear solves\s*=\s*([\d\s]+)\(", stdout)
    assert m, "no 'Linear solves' line in the run report"
    return int(re.sub(r"\D", "", m.group(1)))


def _compare(h5py, one, many, predicted):
    with h5py.File(str(one), "r") as f, h5py.File(str(many), "r") as g:
        for name in (*DATASETS, *predicted):
            np.testing.assert_allclose(np.asarray(g[name]), np.asarray(f[name]), rtol=RTOL, atol=RTOL * np.max(np.abs(f[name])),
                                       err_msg=name)
        np.testing.assert_allclose(float(np.ravel(g.attrs["rms_predicted"])[0]), float(np.ravel(f.attrs["rms_predicted"])[0]), rtol=RTOL)


def _pair(binary, bundle, tmp_path, args, nprocs_one, teams, nprocs_many, schedule="static"):
    p1 = _run(binary, bundle, tmp_path, "one", args, nprocs_one)
    assert p1.returncode == 0, f"one team failed:\n{p1.stdout[-3000:]}\n{p1.stderr[-3000:]}"
    pg = _run(binary, bundle, tmp_path, "many", [*args, "-petgem_teams", str(teams), "-petgem_team_schedule", schedule], nprocs_many)
    assert pg.returncode == 0, f"{teams} teams failed:\n{pg.stdout[-3000:]}\n{pg.stderr[-3000:]}"
    assert re.search(rf"Teams\s+= {teams} x {nprocs_many // teams} ranks\n", pg.stdout)
    assert re.search(rf"Schedule\s+= {schedule}\n", pg.stdout)
    assert not re.search(r"^ Teams:", p1.stdout, re.M)
    assert _solves(pg.stdout) == _solves(p1.stdout)
    return tmp_path / "one.h5", tmp_path / "many.h5"


def _check_pair(h5py, binary, bundle, tmp_path, args, nprocs_one, teams, nprocs_many, predicted, schedule):
    one, many = _pair(binary, bundle, tmp_path, args, nprocs_one, teams, nprocs_many, schedule)
    _compare(h5py, one, many, predicted)


def _datasets(h5py, one, many, names, rtol):
    with h5py.File(str(one), "r") as f, h5py.File(str(many), "r") as g:
        for name in names:
            a = np.asarray(f[name])
            np.testing.assert_allclose(np.asarray(g[name]), a, rtol=rtol, atol=rtol * np.max(np.abs(a)), err_msg=name)


@pytest.mark.e2e
@SCHEDULES
def test_csem_two_teams(schedule, tmp_path, h5py_mod):
    binary = _binary("im.csem", "PETGEM_IM_CSEM")
    _check_pair(h5py_mod, binary, CSEM_BUNDLE, tmp_path, ["-im_data_components", "Ex", "-im_max_iter", "2"], 2, 2, 4, ("predicted_Ex",),
                schedule)


@pytest.mark.e2e
@SCHEDULES
def test_mt_idle_team(schedule, tmp_path, h5py_mod):
    binary = _binary("im.mt", "PETGEM_IM_MT")
    args = ["-order", "1", "-im_max_iter", "1", "-im_lbfgs_memory", "2", "-im_lambda", "0.1", "-im_mt_components", "Zxy,Zyx,Tzx,Tzy"]
    _check_pair(h5py_mod, binary, MT_BUNDLE, tmp_path, args, 1, 3, 3, ("predicted_Zxy", "predicted_Tzy"), schedule)


@pytest.mark.e2e
@pytest.mark.parametrize("extra, schedule", [([], "static"), (["-im_anisotropy", "vti"], "static"), ([], "dynamic")],
                         ids=["isotropic", "vti", "dynamic"])
def test_mt_precond(extra, schedule, tmp_path, h5py_mod):
    binary = _binary("im.mt", "PETGEM_IM_MT")
    args = ["-order", "1", "-im_max_iter", "1", "-im_lbfgs_memory", "2", "-im_lambda", "0.1", "-im_mt_components", "Zxy,Zyx,Tzx,Tzy",
            "-im_precond_probes", "64", *extra]
    one, many = _pair(binary, MT_BUNDLE, tmp_path, args, 1, 3, 3, schedule)
    _compare(h5py_mod, one, many, ("predicted_Zxy", "hessian_diagonal"))


@pytest.mark.e2e
def test_csem_gradient_check(tmp_path, h5py_mod):
    binary = _binary("im.csem", "PETGEM_IM_CSEM")
    args = ["-im_data_components", "Ex", "-im_gradient_check", "-im_gradient_check_eps", "1e-2,1e-3"]
    one, many = _pair(binary, CSEM_BUNDLE, tmp_path, args, 2, 2, 4)
    _datasets(h5py_mod, one, many, ("gradient_check_adjoint", "gradient_check_objective_gradient"), RTOL)
    _datasets(h5py_mod, one, many, ("gradient_check_fd", "gradient_check_objective_fd"), 1e-6)


@pytest.mark.e2e
@SCHEDULES
def test_mt_jacobian(schedule, tmp_path, h5py_mod):
    binary = _binary("im.mt", "PETGEM_IM_MT")
    args = ["-order", "1", "-im_jacobian", "-im_jacobian_check", "-im_jacobian_write", "-im_gradient_check_eps", "1e-2,1e-3",
            "-im_mt_components", "Zxy,Zyx,Tzx,Tzy", "-im_posterior", "-im_posterior_psf", "0,0,-500"]
    one, many = _pair(binary, MT_BUNDLE, tmp_path, args, 1, 3, 3, schedule)
    _datasets(h5py_mod, one, many, ("jacobian", "sensitivity", "predicted_Zxy", "predicted_Tzy", "posterior_eigenvalues", "posterior_std",
                                    "posterior_psf"), 1e-9)
    _datasets(h5py_mod, one, many, ("jacobian_check_fd_error",), 1e-3)
    with h5py_mod.File(str(one), "r") as f, h5py_mod.File(str(many), "r") as g:
        for name in ("jacobian_adjoint_solves", "posterior_rank"):
            assert int(np.ravel(g.attrs[name])[0]) == int(np.ravel(f.attrs[name])[0]), name
        assert float(np.ravel(g.attrs["jacobian_check_adjoint_error"])[0]) < 1e-10


@pytest.mark.e2e
def test_unsupported(tmp_path):
    fm = find_binary("fm.csem", "PETGEM_FM_CSEM")
    if fm is None:
        pytest.skip("fm.csem binary not found (set PETGEM_FM_CSEM or build build/fm.csem)")
    proc = run_kernel(fm, ["-input_filename", str(CSEM_BUNDLE), "-output_dir", str(tmp_path), "-petgem_teams", "2"], 2)
    assert proc.returncode != 0
    assert "fm.csem does not support -petgem_teams > 1" in proc.stdout + proc.stderr


@pytest.mark.e2e
def test_csem_auto(tmp_path, h5py_mod):
    binary = _binary("im.csem", "PETGEM_IM_CSEM")
    args = ["-im_data_components", "Ex", "-im_max_iter", "1"]
    p1 = _run(binary, CSEM_BUNDLE, tmp_path, "one", args, 2)
    assert p1.returncode == 0, p1.stdout[-3000:] + p1.stderr[-3000:]
    options = tmp_path / "options.txt"
    options.write_text(f"# bundle\n-input_filename {CSEM_BUNDLE}\n")
    pa = run_kernel(binary, ["-options_file", str(options), "-output_dir", str(tmp_path), "-output_filename", "auto", *args,
                             *DIRECT_SOLVER, "-petgem_teams", "auto"], 4)
    assert pa.returncode == 0, pa.stdout[-3000:] + pa.stderr[-3000:]
    assert re.search(r"Teams \(auto\)\s+= 2 x 2 ranks \(largest divisor of 4 ranks <= 2 frequencies; >= 1 ranks per team\)\n", pa.stdout)
    assert re.search(r"Teams\s+= 2 x 2 ranks\n", pa.stdout)
    _compare(h5py_mod, tmp_path / "one.h5", tmp_path / "auto.h5", ("predicted_Ex",))
    pm = _run(binary, CSEM_BUNDLE, tmp_path, "min", [*args, "-petgem_teams", "auto", "-petgem_team_min_ranks", "3"], 4)
    assert pm.returncode == 0, pm.stdout[-3000:] + pm.stderr[-3000:]
    assert re.search(r"Teams \(auto\)\s+= 1 x 4 ranks \(largest divisor of 4 ranks <= 2 frequencies; >= 3 ranks per team\)\n", pm.stdout)


@pytest.mark.e2e
def test_mt_auto_one_team(tmp_path, h5py_mod):
    binary = _binary("im.mt", "PETGEM_IM_MT")
    args = ["-order", "1", "-im_max_iter", "1", "-im_lbfgs_memory", "2", "-im_lambda", "0.1", "-im_mt_components", "Zxy,Zyx"]
    p1 = _run(binary, MT_BUNDLE, tmp_path, "one", args, 3)
    assert p1.returncode == 0, p1.stdout[-3000:] + p1.stderr[-3000:]
    pa = _run(binary, MT_BUNDLE, tmp_path, "auto", [*args, "-petgem_teams", "auto"], 3)
    assert pa.returncode == 0, pa.stdout[-3000:] + pa.stderr[-3000:]
    assert re.search(r"Teams \(auto\)\s+= 1 x 3 ranks \(largest divisor of 3 ranks <= 2 frequencies; >= 1 ranks per team\)\n", pa.stdout)
    assert re.search(r"MPI ranks\s+= 3\n", pa.stdout)
    _compare(h5py_mod, tmp_path / "one.h5", tmp_path / "auto.h5", ("predicted_Zxy",))


@pytest.mark.e2e
def test_auto_errors(tmp_path):
    binary = _binary("im.csem", "PETGEM_IM_CSEM")
    proc = run_kernel(binary, ["-output_dir", str(tmp_path), "-petgem_teams", "auto"], 2)
    assert proc.returncode != 0
    assert "-petgem_teams auto needs -input_filename" in proc.stdout + proc.stderr
    proc = run_kernel(binary, ["-input_filename", str(tmp_path / "missing.h5"), "-output_dir", str(tmp_path), "-petgem_teams", "auto"], 2)
    assert proc.returncode != 0
    assert "-petgem_teams auto cannot read the work units of" in proc.stdout + proc.stderr
