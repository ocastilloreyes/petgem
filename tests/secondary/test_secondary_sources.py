"""fm.csem secondary-field formulation with grouped, wire and magnetic sources.

Same bundle and run settings as test_secondary_fm.py (order 1, 1 Hz, MUMPS,
2 ranks), with the /sources group replaced by sources near the original
dipole at (0, -4000, 0):

  * layered background, two dipoles of one transmitter: the fields equal the
    sum of the fields of the two dipoles as separate transmitters;
  * layered background, a 200 m wire: the secondary fields agree with those
    of the model background and the total fields with the total-field
    formulation, with the tolerances of test_secondary_fm.py;
  * model background, a magnetic dipole: the total fields equal those of the
    total-field formulation; the layered background rejects it.
"""
import re

import numpy as np
import pytest

from fmcsem_testlib import DIRECT_SOLVER, FIELD_COMPONENTS, REPO_ROOT, find_binary, run_kernel, write_source_rows

pytestmark = pytest.mark.slow

BUNDLE = REPO_ROOT / "tests" / "secondary" / "fm.h5"
NPROCS = 2
IDENTITY_RTOL = 1e-8
SECONDARY_RTOL = 5e-2
TOTAL_RTOL = {"Ex": 5e-2, "Ey": 2e-1, "Ez": 2e-1, "Hx": 3e-1, "Hy": 5e-2, "Hz": 5e-2}
FREQ, Y0 = 1.0, -4000.0
ELECTRIC, MAGNETIC, WIRE = 0, 1, 2


def fields(h5py, path, source=1, group="fields"):
    out = {}
    with h5py.File(str(path), "r") as f:
        g = f[f"/sources/src{source}/{group}"]
        for comp in FIELD_COMPONENTS:
            a = np.asarray(g[comp])
            out[comp] = a[:, 0] + 1j * a[:, 1]
    return out


def max_rel(a, b):
    return {c: float(np.abs(a[c] - b[c]).max() / np.abs(b[c]).max()) for c in FIELD_COMPONENTS}


@pytest.fixture(scope="module")
def fm(tmp_path_factory, h5py_mod):
    binary = find_binary("fm.csem", "PETGEM_FM_CSEM")
    if binary is None:
        pytest.skip("fm.csem binary not found (set PETGEM_FM_CSEM or build build/fm.csem)")
    if not BUNDLE.exists():
        pytest.skip(f"{BUNDLE} not present - run `bash tests/secondary/build_bundle.sh` first")
    outdir = tmp_path_factory.mktemp("secondary_sources")

    def run(name, rows, args=(), expect_ok=True):
        bundle = outdir / f"{name}.in.h5"
        write_source_rows(h5py_mod, BUNDLE, bundle, rows)
        proc = run_kernel(binary, ["-input_filename", str(bundle), "-output_dir", str(outdir), "-output_filename", name, *args,
                                   *DIRECT_SOLVER], NPROCS)
        if expect_ok:
            assert proc.returncode == 0, f"fm.csem {name} failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
        return proc, outdir / f"{name}.h5"

    return run


SECONDARY = ["-csem_formulation", "secondary"]


@pytest.mark.e2e
def test_grouped_dipoles_layered(fm, h5py_mod):
    pair = [[FREQ, -50.0, Y0, 0.0, 1.0, 1.0, 0.0, 0.0, 0, ELECTRIC], [FREQ, 50.0, Y0, 0.0, 1.0, 1.0, 0.0, 30.0, 1, ELECTRIC]]
    _, separate = fm("separate", pair, SECONDARY)
    grouped_rows = [r[:8] + [0, ELECTRIC] for r in pair]
    proc, grouped = fm("grouped", grouped_rows, SECONDARY)
    assert "Source records           = 2 electric dipoles" in proc.stdout
    assert re.search(r"^\s+1  electric dipole\s+2  ", proc.stdout, re.M), "no table row with 2 records"
    total = {c: fields(h5py_mod, separate, 1)[c] + fields(h5py_mod, separate, 2)[c] for c in FIELD_COMPONENTS}
    err = max_rel(fields(h5py_mod, grouped), total)
    assert max(err.values()) < IDENTITY_RTOL, f"grouped against summed dipoles: {err}"


@pytest.mark.e2e
def test_wire_layered(fm, h5py_mod):
    wire = [[FREQ, 0.0, Y0, 0.0, 1.0, 200.0, 0.0, 0.0, 0, WIRE]]
    _, total = fm("wire_total", wire)
    _, model = fm("wire_model", wire, SECONDARY + ["-csem_primary", "model"])
    _, layered = fm("wire_layered", wire, SECONDARY)
    sec = max_rel(fields(h5py_mod, layered, group="secondary_fields"), fields(h5py_mod, model, group="secondary_fields"))
    assert max(sec.values()) < SECONDARY_RTOL, f"wire secondary fields, layered against model background: {sec}"
    tot = max_rel(fields(h5py_mod, layered), fields(h5py_mod, total))
    assert all(tot[c] < TOTAL_RTOL[c] for c in FIELD_COMPONENTS), f"wire total fields, layered against total field: {tot}"


@pytest.mark.e2e
def test_magnetic_dipole_model_background(fm, h5py_mod):
    magnetic = [[FREQ, 0.0, Y0, -10.0, 1.0, 100.0, 90.0, 0.0, 0, MAGNETIC]]
    _, total = fm("mag_total", magnetic)
    _, model = fm("mag_model", magnetic, SECONDARY + ["-csem_primary", "model"])
    err = max_rel(fields(h5py_mod, model), fields(h5py_mod, total))
    assert max(err.values()) < IDENTITY_RTOL, f"magnetic dipole, model background against total field: {err}"
    proc, _ = fm("mag_layered", magnetic, SECONDARY, expect_ok=False)
    assert proc.returncode != 0 and "magnetic dipole" in proc.stdout + proc.stderr
