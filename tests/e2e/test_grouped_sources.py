"""Grouped dipoles (/sources/transmitter) in fm.csem.

The unit-cube bundle with its dipole split into two half-length dipoles of one
transmitter must give the responses of the original bundle, at orders 1 and 2,
on 1 and 2 ranks. Both bundles run at 100 kHz (skin depth 1.6 m in the 1 S/m
cube): at the 2 Hz of the bundle the system amplifies the run-to-run round-off
of the parallel MUMPS factorization to about 1e-7.
"""
import re
import shutil

import numpy as np
import pytest

from fmcsem_testlib import DIRECT_SOLVER, FIELD_COMPONENTS, INPUT_BUNDLE, load_fields, run_kernel, split_sources

RTOL = 1.0e-8
FREQ = 1.0e5


@pytest.fixture(scope="module")
def grouped_bundle(h5py_mod, tmp_path_factory):
    if not INPUT_BUNDLE.exists():
        pytest.skip(f"{INPUT_BUNDLE} not present - run examples/fm_csem_unit_cube/scripts/build_bundles.sh first")
    work = tmp_path_factory.mktemp("grouped")
    single, grouped = work / "input_single.h5", work / "input_grouped.h5"
    shutil.copy(INPUT_BUNDLE, single)
    with h5py_mod.File(str(single), "r+") as f:
        f["sources/freq"][:, 0] = FREQ
    split_sources(h5py_mod, single, grouped)
    return single, grouped


@pytest.mark.e2e
@pytest.mark.parametrize("order, nprocs", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_grouped_dipoles_match_single_dipole(fm_csem_binary, grouped_bundle, h5py_mod, tmp_path, order, nprocs):
    runs = {}
    for label, bundle in zip(("single", "grouped"), grouped_bundle):
        args = ["-input_filename", str(bundle), "-order", str(order), "-output_dir", str(tmp_path),
                "-output_filename", label, *DIRECT_SOLVER]
        proc = run_kernel(fm_csem_binary, args, nprocs)
        assert proc.returncode == 0, f"fm.csem failed ({label}):\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
        runs[label] = load_fields(h5py_mod, tmp_path / f"{label}.h5")
    assert "Source records           = 2 electric dipoles" in proc.stdout
    assert re.search(r"^\s+1  electric dipole\s+2  ", proc.stdout, re.M), "no table row with 2 records"

    for comp in FIELD_COMPONENTS:
        ref, got = runs["single"][comp], runs["grouped"][comp]
        err = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
        assert err < RTOL, f"{comp}: grouped dipoles differ from the single dipole by {err:.2e}"

    with h5py_mod.File(str(tmp_path / "grouped.h5"), "r") as f:
        assert int(np.asarray(f.attrs["num_sources"]).ravel()[0]) == 1
        assert int(np.asarray(f["sources/src1"].attrs["num_records"]).ravel()[0]) == 2
