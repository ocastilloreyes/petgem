"""Entries, operator setups and data misfit of im.csem on the reduced im_csem_block bundle.

  * Two transmitters per frequency, the second a copy of the first and its
    rows interleaved with the first (1, 10, 1, 10 Hz): the gradient check
    gives twice the data-misfit derivatives of tests/im/input.h5 with the same
    number of operator setups, one per frequency and evaluation.
  * -im_huber: the gradient check of the Huber misfit has a small error, its
    derivative differs from the L2 one, and the reported RMS stays the L2 RMS.
  * /observed/Ex_error: the weights are 1 / max(error level |d|, e); errors of
    twice the error level halve the RMS and NaN errors leave it unchanged.

Same run settings as test_im_components.py: order 1, 1 and 10 Hz, MUMPS, 2 ranks.
"""
import re
import shutil

import numpy as np
import pytest

from fmcsem_testlib import DIRECT_SOLVER, REPO_ROOT, SOURCE_DATASETS, find_binary, run_kernel, write_source_rows

pytestmark = pytest.mark.slow

BUNDLE = REPO_ROOT / "tests" / "im" / "input.h5"
STEPS = (1e-2, 1e-3)
REL_ERROR_MAX = 1e-6
HUBER = 1.0


def _run(tmp_path, bundle, name, args):
    binary = find_binary("im.csem", "PETGEM_IM_CSEM")
    if binary is None:
        pytest.skip("im.csem binary not found (set PETGEM_IM_CSEM or build build/im.csem)")
    if not BUNDLE.exists():
        pytest.skip(f"{BUNDLE} not present - run `bash tests/im/build_bundle.sh` first")
    proc = run_kernel(binary, ["-input_filename", str(bundle), "-output_dir", str(tmp_path), "-output_filename", name,
                               "-im_data_components", "Ex", *args, *DIRECT_SOLVER], 2)
    assert proc.returncode == 0, f"im.csem failed ({name}):\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    return proc, tmp_path / f"{name}.h5"


def _gradient_check(tmp_path, bundle, name, args=()):
    proc, out = _run(tmp_path, bundle, name, ["-im_gradient_check", "-im_gradient_check_eps",
                                              ",".join(str(eps) for eps in STEPS), *args])
    with pytest.importorskip("h5py").File(str(out), "r") as f:
        fd = np.asarray(f["gradient_check_fd"])[:, 0]
        adjoint = np.asarray(f["gradient_check_adjoint"])[:, 0]
    return proc, fd, adjoint


def _rms(h5py, out):
    with h5py.File(str(out), "r") as f:
        return float(np.asarray(f["rms_history"])[0, 0]), float(np.ravel(f.attrs["rms_predicted"])[0])


def _operator_setups(stdout):
    m = re.search(r"Operator setups\s*=\s*([\d\s]+)\n", stdout)
    assert m, "no 'Operator setups' line in the run report"
    return int(re.sub(r"\D", "", m.group(1)))


def _two_transmitters(h5py, dst):
    """Copy of BUNDLE with a second, identical transmitter per frequency, rows interleaved by transmitter."""
    with h5py.File(str(BUNDLE), "r") as f:
        g = f["sources"]
        n = g["freq"].shape[0]
        cols = {name: np.asarray(g[name])[:, 0].reshape(n, width) for name, width in SOURCE_DATASETS.items()}
    rows = [[cols["freq"][j, 0], *cols["position"][j], cols["current"][j, 0], cols["length"][j, 0],
             cols["dipAngle"][j, 0], cols["azimuthAngle"][j, 0], tx, 0] for tx in (0, 1) for j in range(n)]
    write_source_rows(h5py, BUNDLE, dst, rows)
    with h5py.File(str(dst), "r+") as f:
        obs = f["observed"]
        for name in list(obs):
            data = np.asarray(obs[name])
            attrs = dict(obs[name].attrs)
            del obs[name]
            obs.create_dataset(name, data=np.concatenate([data, data]))
            obs[name].attrs.update(attrs)


def _with_errors(h5py, dst, factor):
    """Copy of BUNDLE with /observed/Ex_error = factor x error level x |Ex| (NaN when factor is None)."""
    shutil.copy(BUNDLE, dst)
    with h5py.File(str(dst), "r+") as f:
        obs = np.asarray(f["observed/Ex"])
        level = float(f["observed"].attrs["error_level"])
        err = np.full(obs.shape, np.nan) if factor is None else factor * level * np.abs(obs)
        f["observed"].create_dataset("Ex_error", data=err)


@pytest.mark.e2e
def test_shared_operators(tmp_path, h5py_mod):
    doubled = tmp_path / "two_tx.h5"
    _two_transmitters(h5py_mod, doubled)
    p_single, fd_single, adj_single = _gradient_check(tmp_path, BUNDLE, "single")
    p_double, fd_double, adj_double = _gradient_check(tmp_path, doubled, "double")

    assert re.search(r"Number of entries\s+= 4\n", p_double.stdout)
    np.testing.assert_allclose(fd_double, 2.0 * fd_single, rtol=1e-8)
    np.testing.assert_allclose(adj_double, 2.0 * adj_single, rtol=1e-8)
    assert _operator_setups(p_double.stdout) == _operator_setups(p_single.stdout)


@pytest.mark.e2e
def test_huber(tmp_path, h5py_mod):
    _, _, adj_l2 = _gradient_check(tmp_path, BUNDLE, "gc_l2")
    proc, fd, adjoint = _gradient_check(tmp_path, BUNDLE, "gc_huber", ["-im_huber", str(HUBER)])
    assert "Huber, threshold 1 data errors" in proc.stdout

    error = np.abs(fd - adjoint) / np.abs(adjoint)
    assert error[-1] < REL_ERROR_MAX, f"relative error {error}"
    assert abs(adjoint[0] - adj_l2[0]) > 1e-3 * abs(adj_l2[0]), "no datum above the Huber threshold"

    _, out_l2 = _run(tmp_path, BUNDLE, "fwd_l2", ["-im_max_iter", "0"])
    _, out_huber = _run(tmp_path, BUNDLE, "fwd_huber", ["-im_max_iter", "0", "-im_huber", str(HUBER)])
    np.testing.assert_allclose(_rms(h5py_mod, out_huber), _rms(h5py_mod, out_l2), rtol=1e-10)
    with h5py_mod.File(str(out_huber), "r") as f:
        assert float(np.ravel(f.attrs["huber"])[0]) == HUBER


@pytest.mark.e2e
def test_standard_errors(tmp_path, h5py_mod):
    _, out_ref = _run(tmp_path, BUNDLE, "ref", ["-im_max_iter", "0"])
    rms_ref = _rms(h5py_mod, out_ref)

    double = tmp_path / "err2.h5"
    _with_errors(h5py_mod, double, 2.0)
    proc, out = _run(tmp_path, double, "err2", ["-im_max_iter", "0"])
    assert "max(error, error level x |d|), error from /observed/Ex_error" in proc.stdout
    np.testing.assert_allclose(_rms(h5py_mod, out), 0.5 * np.asarray(rms_ref), rtol=1e-10)

    nan = tmp_path / "err_nan.h5"
    _with_errors(h5py_mod, nan, None)
    _, out = _run(tmp_path, nan, "err_nan", ["-im_max_iter", "0"])
    np.testing.assert_allclose(_rms(h5py_mod, out), rms_ref, rtol=1e-10)
