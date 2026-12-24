"""Grouped transmitters in im.csem on the reduced im_csem_block bundle.

Every entry of tests/im/input.h5 split into two half-length dipoles of one
transmitter (/sources/transmitter) gives the entries, the misfit and the
gradient check of the original bundle. Same run settings as
test_im_components.py: order 1, 1 and 10 Hz, MUMPS, 2 ranks.
"""
import numpy as np
import pytest

from fmcsem_testlib import DIRECT_SOLVER, REPO_ROOT, find_binary, run_kernel, split_sources

pytestmark = pytest.mark.slow

BUNDLE = REPO_ROOT / "tests" / "im" / "input.h5"
STEPS = (1e-2, 1e-3)
RTOL = 1e-8


def _run(binary, bundle, tmp_path, name):
    proc = run_kernel(binary, ["-input_filename", str(bundle), "-output_dir", str(tmp_path), "-output_filename", name,
                               "-im_gradient_check", "-im_data_components", "Ex,Zxy",
                               "-im_gradient_check_eps", ",".join(str(eps) for eps in STEPS), *DIRECT_SOLVER], 2)
    assert proc.returncode == 0, f"im.csem failed ({name}):\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    return proc, tmp_path / f"{name}.h5"


@pytest.mark.e2e
def test_grouped_entries_match_single_dipoles(tmp_path, h5py_mod):
    binary = find_binary("im.csem", "PETGEM_IM_CSEM")
    if binary is None:
        pytest.skip("im.csem binary not found (set PETGEM_IM_CSEM or build build/im.csem)")
    if not BUNDLE.exists():
        pytest.skip(f"{BUNDLE} not present - run `bash tests/im/build_bundle.sh` first")
    grouped = tmp_path / "grouped.in.h5"
    n = split_sources(h5py_mod, BUNDLE, grouped)

    p_single, single = _run(binary, BUNDLE, tmp_path, "single")
    p_grouped, out = _run(binary, grouped, tmp_path, "grouped")
    assert f"Number of entries        = {n}" in p_grouped.stdout
    assert "Records" in p_grouped.stdout

    with h5py_mod.File(str(single), "r") as f, h5py_mod.File(str(out), "r") as g:
        for name in ("gradient_check_fd", "gradient_check_adjoint"):
            a, b = np.asarray(f[name])[:, 0], np.asarray(g[name])[:, 0]
            assert np.allclose(b, a, rtol=RTOL, atol=0.0), f"{name}: grouped {b} against single {a}"
        fd, adjoint = np.asarray(g["gradient_check_fd"])[:, 0], np.asarray(g["gradient_check_adjoint"])[:, 0]
    assert abs(fd[-1] - adjoint[-1]) / abs(adjoint[-1]) < 1e-6
