"""Rank teams of fm.tdcsem (-petgem_teams).

The half-space bundle of tests/tdcsem with three transmitters: the x-directed
dipole, a y-directed dipole and an x-directed dipole 50 m off the line given
as two grouped records. Order 1, direct LU (MUMPS). Against one team:
  * 3 teams of 1 rank and 2 teams of 1 rank (transmitters split 1 + 2)
    give the same time samples and fields (relative 1e-10) and the same
    transmitter attributes,
  * -petgem_teams auto on 2 ranks gives 2 teams (3 transmitters),
  * more teams than transmitters stops with an error.
"""
import re

import numpy as np
import pytest

from fmcsem_testlib import DIRECT_SOLVER, REPO_ROOT, run_kernel, write_source_rows

pytestmark = pytest.mark.slow

BUNDLE = REPO_ROOT / "tests" / "tdcsem" / "input.h5"
FIELDS = ("Ex", "Ey", "Ez", "dBxdt", "dBydt", "dBzdt")
STEPPING = ["-tdcsem_t_end", "1.0e-2", "-tdcsem_atsd_steps", "25", "-tdcsem_atsd_rtol", "0.01"]
ROWS = [[0, 0, 0, -1, 1, 1.0, 0, 0, 0, 0],
        [0, 0, 0, -1, 1, 1.0, 0, 90, 1, 0],
        [0, 0, 50, -1, 1, 0.5, 0, 0, 2, 0],
        [0, 0, 50, -1, 1, 0.5, 0, 0, 2, 0]]
RTOL = 1.0e-10


@pytest.fixture(scope="module")
def three_tx(h5py_mod, tmp_path_factory):
    if not BUNDLE.exists():
        pytest.skip(f"{BUNDLE} not present - run `bash tests/tdcsem/build_bundle.sh` first")
    path = tmp_path_factory.mktemp("tdcsem_teams") / "input_3tx.h5"
    write_source_rows(h5py_mod, BUNDLE, path, ROWS)
    return path


def _run(binary, bundle, outdir, stem, nprocs, extra=()):
    args = ["-order", "1", "-input_filename", str(bundle), "-output_dir", str(outdir), "-output_filename", stem,
            *STEPPING, *DIRECT_SOLVER, *extra]
    return run_kernel(binary, args, nprocs), outdir / f"{stem}.h5"


def _read(h5py, path):
    with h5py.File(str(path), "r") as f:
        out = {"times": np.asarray(f["times"]).ravel()[::1], "num_sources": int(np.asarray(f.attrs["num_sources"]).ravel()[0])}
        for k in range(1, 4):
            g = f[f"sources/src{k}"]
            out[k] = {name: np.asarray(g[f"fields/{name}"]) for name in FIELDS}
            out[k]["attrs"] = {a: np.asarray(g.attrs[a]) for a in g.attrs}
    return out


@pytest.mark.e2e
@pytest.mark.parametrize("request_, teams", [("2", 2), ("3", 3), ("auto", 2)], ids=["2", "3", "auto"])
def test_teams_match_one_team(request_, teams, fm_tdcsem_binary, three_tx, h5py_mod, tmp_path):
    p1, o1 = _run(fm_tdcsem_binary, three_tx, tmp_path, "one", 1)
    assert p1.returncode == 0, f"one team failed:\n{p1.stdout[-3000:]}\n{p1.stderr[-3000:]}"
    pg, og = _run(fm_tdcsem_binary, three_tx, tmp_path, "many", teams, ["-petgem_teams", request_])
    assert pg.returncode == 0, f"{teams} teams failed:\n{pg.stdout[-3000:]}\n{pg.stderr[-3000:]}"
    assert re.search(rf"Teams\s+= {teams} x 1 ranks\n", pg.stdout)
    if request_ == "auto":
        assert f"= {teams} x 1 ranks (largest divisor of {teams} ranks <= 3 transmitters; >= 1 ranks per team)" in pg.stdout
    a, b = _read(h5py_mod, o1), _read(h5py_mod, og)
    assert a["num_sources"] == b["num_sources"] == 3
    assert np.array_equal(a["times"], b["times"])
    for k in range(1, 4):
        for name in FIELDS:
            scale = np.max(np.abs(a[k][name]))
            err = np.max(np.abs(a[k][name] - b[k][name])) / scale
            assert err < RTOL, f"src{k} {name}: {teams} teams differ from one team by {err:.2e}"
        assert a[k]["attrs"].keys() == b[k]["attrs"].keys()
        for name, value in a[k]["attrs"].items():
            assert np.array_equal(value, b[k]["attrs"][name]), f"src{k} attribute {name} differs"


@pytest.mark.e2e
def test_more_teams_than_transmitters(fm_tdcsem_binary, h5py_mod, tmp_path):
    if not BUNDLE.exists():
        pytest.skip(f"{BUNDLE} not present")
    proc, _ = _run(fm_tdcsem_binary, BUNDLE, tmp_path, "too_many", 2, ["-petgem_teams", "2"])
    assert proc.returncode != 0
    assert "exceeds the 1 transmitters" in proc.stdout + proc.stderr
