"""Wire and magnetic-dipole sources of fm.csem on the unit-cube bundle.

At 100 kHz (skin depth 1.6 m in the 1 S/m cube) the system is well
conditioned, so identities of the right-hand side hold to round-off in the
fields:

  * a wire along mesh edges equals the dipoles at the 2-point Gauss-Legendre
    nodes of each edge (orders 1-3), and does not depend on the number of ranks;
  * a wire split into two records of one transmitter equals the wire;
  * a wire across cells converges to the sum of its midpoint dipoles (O(1/n):
    N . d jumps across the faces the wire crosses);
  * a magnetic dipole equals a small square loop of wires inside one cell
    (Stokes: I closed-integral N.dl = I a^2 n . curl N, exact at orders 1 and 2).
"""
import re

import numpy as np
import pytest

from fmcsem_testlib import DIRECT_SOLVER, FIELD_COMPONENTS, INPUT_BUNDLE, load_fields, run_kernel, write_source_rows

FREQ = 1.0e5
H = 1.0 / 6.0
ELECTRIC, MAGNETIC, WIRE = 0, 1, 2
EXACT_RTOL = 1.0e-9


def row(x, length, dip=0.0, azimuth=0.0, tx=0, kind=ELECTRIC, current=1.0):
    return [FREQ, *x, current, length, dip, azimuth, tx, kind]


def segment_rows(start, end, tx=0):
    start, end = np.asarray(start, float), np.asarray(end, float)
    d = end - start
    length = np.linalg.norm(d)
    dip = np.degrees(np.arcsin(d[2] / length))
    azimuth = np.degrees(np.arctan2(d[1], d[0]))
    return row(0.5 * (start + end), length, dip, azimuth, tx, WIRE)


def max_rel(a, b):
    return max(float(np.abs(a[c] - b[c]).max() / np.abs(b[c]).max()) for c in FIELD_COMPONENTS)


@pytest.fixture
def fm(fm_csem_binary, h5py_mod, tmp_path):
    if not INPUT_BUNDLE.exists():
        pytest.skip(f"{INPUT_BUNDLE} not present - run examples/fm_csem_unit_cube/scripts/build_bundles.sh first")

    def run(label, rows, order=1, nprocs=1):
        bundle = tmp_path / f"{label}.in.h5"
        write_source_rows(h5py_mod, INPUT_BUNDLE, bundle, rows)
        proc = run_kernel(fm_csem_binary, ["-input_filename", str(bundle), "-order", str(order), "-output_dir", str(tmp_path),
                                           "-output_filename", label, *DIRECT_SOLVER], nprocs)
        assert proc.returncode == 0, f"fm.csem failed ({label}):\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
        run.stdout = proc.stdout
        return load_fields(h5py_mod, tmp_path / f"{label}.h5")

    return run


@pytest.mark.e2e
@pytest.mark.parametrize("order, nprocs", [(1, 1), (2, 1), (3, 1), (1, 2), (2, 2)])
def test_wire_on_edges_equals_gauss_dipoles(fm, order, nprocs):
    x0, x1 = H, 5 * H
    wire = [segment_rows([x0, 0.5, 0.5], [x1, 0.5, 0.5])]
    g = H / (2.0 * np.sqrt(3.0))
    dipoles = [row([x + 0.5 * H + s, 0.5, 0.5], 0.5 * H) for x in np.arange(x0, x1 - 1e-12, H) for s in (-g, g)]
    fields = fm("wire", wire, order, nprocs)
    assert re.search(r"^\s+\d+  wire\s", fm.stdout, re.M), "no wire row in the source table"
    err = max_rel(fields, fm("dipoles", dipoles, order, nprocs))
    assert err < EXACT_RTOL, f"wire along edges against Gauss dipoles: {err:.2e}"


@pytest.mark.e2e
@pytest.mark.parametrize("order", [1, 2])
def test_split_wire_equals_wire(fm, order):
    a, b = np.array([0.23, 0.31, 0.44]), np.array([0.71, 0.62, 0.58])
    m = a + 0.37 * (b - a)
    one = fm("one", [segment_rows(a, b)], order)
    err = max_rel(fm("split", [segment_rows(a, m), segment_rows(m, b)], order), one)
    assert err < EXACT_RTOL, f"split wire against wire: {err:.2e}"
    err = max_rel(fm("one_np2", [segment_rows(a, b)], order, 2), one)
    assert err < EXACT_RTOL, f"wire on 2 ranks against 1 rank: {err:.2e}"


@pytest.mark.e2e
def test_wire_converges_to_dipoles(fm):
    a, b = np.array([0.23, 0.31, 0.44]), np.array([0.71, 0.62, 0.58])
    n = 4000
    d = b - a
    length = np.linalg.norm(d)
    dip, azimuth = np.degrees(np.arcsin(d[2] / length)), np.degrees(np.arctan2(d[1], d[0]))
    dipoles = [row(a + (k + 0.5) / n * d, length / n, dip, azimuth) for k in range(n)]
    err = max_rel(fm("wire", [segment_rows(a, b)], 2), fm("dipoles", dipoles, 2))
    assert err < 2e-3, f"wire against {n} midpoint dipoles: {err:.2e}"


def loop_rows(center, side, dip, azimuth, current=1.0):
    """Square loop of 4 wires, counter-clockwise around n = (dip, azimuth)."""
    al, de = np.radians(azimuth), np.radians(dip)
    n = np.array([np.cos(al) * np.cos(de), np.sin(al) * np.cos(de), np.sin(de)])
    u = np.cross(n, [0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    c = np.asarray(center, float)
    corners = [c + 0.5 * side * (su * u + sv * v) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    rows = [segment_rows(corners[k], corners[(k + 1) % 4]) for k in range(4)]
    for r in rows:
        r[4] = current
    return rows


@pytest.mark.e2e
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("dip, azimuth", [(90.0, 0.0), (30.0, 40.0)])
def test_magnetic_dipole_equals_small_loop(fm, order, dip, azimuth):
    center, side = [0.4123, 0.5711, 0.6247], 2.0e-3
    magnetic = fm("magnetic", [row(center, side ** 2, dip, azimuth, kind=MAGNETIC)], order)
    assert re.search(r"^\s+\d+  magnetic dipole\s", fm.stdout, re.M), "no magnetic dipole row in the source table"
    err = max_rel(fm("loop", loop_rows(center, side, dip, azimuth), order), magnetic)
    assert err < 1e-8, f"magnetic dipole against a {side} m loop: {err:.2e}"


@pytest.mark.e2e
def test_source_attributes(fm, h5py_mod, tmp_path):
    fm("attrs", [segment_rows([0.2, 0.5, 0.5], [0.8, 0.5, 0.5], tx=0), row([0.5, 0.4, 0.6], 0.01, 90.0, tx=1, kind=MAGNETIC)])
    with h5py_mod.File(str(tmp_path / "attrs.h5"), "r") as f:
        t = [f[f"sources/src{k}"].attrs["source_type"] for k in (1, 2)]
    assert [x.decode() if isinstance(x, bytes) else str(x) for x in t] == ["wire", "magnetic dipole"]
