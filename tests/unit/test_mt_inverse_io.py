"""MT inverse input of preprocess.py (-mode im.mt) and utils/make_observed_mt.py."""
import os
import subprocess
import sys

import h5py
import meshio
import numpy as np
import pytest

UTILS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "utils")
sys.path.insert(0, UTILS)
import functions as petgem  # noqa: E402

FREQS = np.array([1.0, 10.0])
ZXY = np.array([[1 + 2j, 3 + 4j], [5 + 6j, np.nan + 1j * np.nan]])


def unit_cube_case(case_dir, freqs=FREQS):
    """Six-tetrahedron unit cube, two receivers, MT frequencies and observed Z, T."""
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                       [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
    tets = np.array([[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6],
                     [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]])
    meshio.write(str(case_dir / "mesh.vtu"),
                 meshio.Mesh(points, [("tetra", tets)], cell_data={"cell_scalars": [np.array([10, 10, 10, 20, 20, 20])]}))
    (case_dir / "receivers.txt").write_text("0.5 0.5 0.9\n0.25 0.5 0.9\n")
    (case_dir / "freqs.txt").write_text("# Frequencies (Hz)\n" + "\n".join(str(f) for f in freqs) + "\n")
    (case_dir / "sigmas.txt").write_text("1.0 1.0 1.0 0\n2.0 2.0 2.0 1\n")
    with h5py.File(case_dir / "obs.h5", "w") as f:
        f.create_dataset("Zxy", data=ZXY)
        f.create_dataset("Zxy_error", data=0.1 * np.abs(ZXY))
        f.create_dataset("Tzx", data=0.1 * ZXY)
        f.create_dataset("Ex", data=ZXY)
        f.create_dataset("frequencies", data=FREQS)


def preprocess(case_dir, **kwargs):
    sx, sy, sz, fixed = petgem.readSigmaTable(str(case_dir / "sigmas.txt"))
    args = {"mt_frequency_filename": "freqs.txt", "observed_filename": ["obs.h5"], **kwargs}
    petgem.runPreprocessing(mode="im.mt", order=1, case_dir=str(case_dir), mesh_filename="mesh.vtu",
                            receiver_filename="receivers.txt", sigma_x=sx, sigma_y=sy, sigma_z=sz,
                            fixed_materials=fixed, **args)


def test_reads_mt_frequencies(tmp_path):
    path = tmp_path / "freqs.txt"
    path.write_text("# Hz\n1.0\n10.0, 100.0\n")
    assert np.array_equal(petgem.readMtFrequenciesText(str(path)), [1.0, 10.0, 100.0])
    path.write_text("1.0\n-2.0\n")
    with pytest.raises(ValueError, match="positive frequencies"):
        petgem.readMtFrequenciesText(str(path))


def test_bundle_holds_frequencies_transfer_functions_and_errors(tmp_path):
    unit_cube_case(tmp_path)
    preprocess(tmp_path)
    bundle = str(tmp_path / "input.h5")
    assert np.array_equal(np.real(petgem.readVectorH5(bundle, "freq", group="/mt")), FREQS)
    with h5py.File(bundle, "r") as f:
        obs = f["observed"]
        assert set(obs) == {"Zxy", "Zxy_error", "Tzx"}
        assert np.array_equal(obs["Zxy"][...], ZXY, equal_nan=True)
        assert np.array_equal(obs["Zxy_error"][...], 0.1 * np.abs(ZXY), equal_nan=True)
        assert obs["Zxy_error"].dtype == np.float64
        assert "error_level" not in obs.attrs
        assert np.array_equal(f["im_meta/fixed_materials"][...], [1])
    params = (tmp_path / "params.txt").read_text()
    assert "-pc_factor_mat_solver_type mumps\n" in params and "-im_max_iter" in params


def test_component_prefix_selects_one_transfer_function(tmp_path):
    unit_cube_case(tmp_path)
    preprocess(tmp_path, observed_filename=["tzx:obs.h5"])
    with h5py.File(tmp_path / "input.h5", "r") as f:
        assert set(f["observed"]) == {"Tzx"}


def test_rejects_frequency_mismatch(tmp_path):
    unit_cube_case(tmp_path, freqs=[1.0, 20.0])
    with pytest.raises(ValueError, match="row 1 holds 10.0 Hz"):
        preprocess(tmp_path)


def test_rejects_complex_errors(tmp_path):
    unit_cube_case(tmp_path)
    with h5py.File(tmp_path / "obs.h5", "a") as f:
        del f["Zxy_error"]
        f.create_dataset("Zxy_error", data=ZXY)
    with pytest.raises(ValueError, match="must be real"):
        preprocess(tmp_path)


@pytest.mark.parametrize("kwargs, match", [
    ({"error_level": 0.05}, "-error_level is not valid"),
    ({"observed_filename": None}, "-observed_filename is required"),
    ({"im_source_filename": "sources.txt"}, "-im_source_filename is not valid"),
])
def test_rejects_invalid_inputs(tmp_path, kwargs, match):
    unit_cube_case(tmp_path)
    with pytest.raises(ValueError, match=match):
        preprocess(tmp_path, **kwargs)


def write_fm_mt(path, freq, zxy, tzx):
    """fm.mt output layout: [N_recv, 2] (Re, Im) datasets under /impedance and /tipper."""
    def pair(values):
        values = np.asarray(values, dtype=complex)
        return np.stack([values.real, values.imag], axis=1)

    with h5py.File(path, "w") as f:
        f.attrs["frequency"] = np.array([freq])
        f.attrs["simulation_type"] = "fm.mt"
        for name, values in (("xx", 0 * zxy), ("xy", zxy), ("yx", -zxy), ("yy", 0 * zxy)):
            f.create_dataset(f"impedance/{name}", data=pair(values))
        f.create_dataset("tipper/x", data=pair(tzx))
        f.create_dataset("tipper/y", data=pair(0 * tzx))


def test_make_observed_mt(tmp_path):
    zxy = {1.0: np.array([1 + 1j, 2 + 2j, 3 + 3j]), 10.0: np.array([4 + 4j, 5 + 5j, 6 + 6j])}
    for freq, values in zxy.items():
        write_fm_mt(tmp_path / f"fm_mt_f{freq:g}.h5", freq, values, 0.1 * values)
    r = petgem.readMtResponses(str(tmp_path / "fm_mt_f10.h5"))
    assert r["frequency"] == 10.0 and np.allclose(r["Zyx"], -zxy[10.0]) and np.allclose(r["Tzx"], 0.1 * zxy[10.0])

    run = subprocess.run([sys.executable, os.path.join(UTILS, "make_observed_mt.py"), "-case_dir", str(tmp_path),
                          "-pattern", "fm_mt_f{freq}.h5", "-freqs", "1,10", "-seed", "3", "-components", "Zxy,Tzx",
                          "-error_floor_z", "0.1", "-output_filename", "obs.h5"],
                         capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    data, freqs, level = petgem.readObservedData(str(tmp_path / "obs.h5"), components=petgem.MT_DATA_COMPONENTS)
    errors = petgem.readObservedErrors(str(tmp_path / "obs.h5"), data)
    assert set(data) == {"Zxy", "Tzx"} and level is None
    assert np.array_equal(freqs, [1.0, 10.0])
    clean = np.vstack([zxy[1.0], zxy[10.0]])
    np.testing.assert_allclose(errors["Zxy"], 0.1 * np.abs(clean))
    np.testing.assert_allclose(errors["Tzx"], 0.02)
    assert np.all(np.abs(data["Zxy"] - clean) < 6 * np.sqrt(2) * errors["Zxy"])
