"""Grouped records (transmitter column) and source types of the source tables and the bundle."""
import os
import sys

import numpy as np
import pytest

UTILS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "utils")
sys.path.insert(0, UTILS)
import functions as petgem  # noqa: E402

from test_background_io import unit_cube_case, write  # noqa: E402

GROUPED = """2.0 0.5 0.45 0.1 1.0 0.1 0.0 0.0 1
2.0 0.5 0.55 0.1 1.0 0.1 0.0 0.0 1
2.0 0.4 0.5 0.1 1.0 0.1 0.0 90.0 2
"""


def preprocess(case_dir, mode="fm.csem", **kwargs):
    sx, sy, sz, _ = petgem.readSigmaTable(str(case_dir / "sigmas.txt"))
    petgem.runPreprocessing(mode=mode, order=1, case_dir=str(case_dir), mesh_filename="mesh.vtu",
                            receiver_filename="receivers.txt", source_filename="sources.txt",
                            sigma_x=sx, sigma_y=sy, sigma_z=sz, **kwargs)


def test_reads_transmitter_column(tmp_path):
    rows = petgem.readSourcesText(write(tmp_path / "s.txt", GROUPED))
    assert rows.shape == (3, 9)
    assert rows[:, 8].tolist() == [1, 1, 2]


def test_reads_legacy_transmitter_column(tmp_path):
    rows = petgem.readSourcesText(write(tmp_path / "s.txt", "2.0\n0 0 0 1 1 0 0 1\n1 0 0 1 1 0 0 1\n"))
    assert rows.shape == (2, 9)
    assert np.all(rows[:, 0] == 2.0)


def test_reads_td_transmitter_column(tmp_path):
    rows = petgem.readTdSourcesText(write(tmp_path / "s.txt", "0 0 0 1 1 0 0 1\n1 0 0 1 1 0 0 2\n"))
    assert rows.shape == (2, 9)
    assert rows[:, 8].tolist() == [1, 2]


def test_without_transmitter_column_is_unchanged(tmp_path):
    rows = petgem.readSourcesText(write(tmp_path / "s.txt", "2.0 0 0 0 1 1 0 0\n"))
    assert rows.shape == (1, 8)


@pytest.mark.parametrize("text, match", [
    ("2 0 0 0 1 1 0 0 1\n2 0 0 0 1 1 0 0 3\n", "without gaps"),
    ("2 0 0 0 1 1 0 0 0\n", "integers >= 1"),
    ("2 0 0 0 1 1 0 0 1.5\n", "integers >= 1"),
    ("2.0\n0 0 0 1 1 0 0 1\n0 0 0 1 1 0 0\n", "every row or on none"),
])
def test_rejects_invalid_transmitter_column(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        petgem.readSourcesText(write(tmp_path / "s.txt", text))


def test_bundle_holds_zero_based_transmitter(tmp_path):
    unit_cube_case(tmp_path)
    write(tmp_path / "sources.txt", GROUPED)
    preprocess(tmp_path)
    bundle = petgem.readBundle(str(tmp_path / "input.h5"))
    assert bundle["sources"].shape == (3, 8)
    assert bundle["transmitter"].tolist() == [0, 0, 1]


def test_bundle_without_transmitter(tmp_path):
    unit_cube_case(tmp_path)
    preprocess(tmp_path)
    assert petgem.readBundle(str(tmp_path / "input.h5"))["transmitter"] is None


def test_grouped_dipoles_take_background(tmp_path):
    unit_cube_case(tmp_path)
    write(tmp_path / "sources.txt", GROUPED)
    preprocess(tmp_path, background_layers_file="layers.txt")
    with petgem.h5py.File(str(tmp_path / "input.h5"), "r") as f:
        assert "background" in f and "sources/transmitter" in f
    assert "-csem_formulation secondary" in (tmp_path / "params.txt").read_text()


TYPED = """2.0 0.5 0.45 0.1 1.0 0.1 0.0 0.0 1 wire
2.0 0.5 0.55 0.1 1.0 0.1 0.0 0.0 1 w
2.0 0.4 0.5 0.1 1.0 0.01 90.0 0.0 2 magnetic
2.0 0.6 0.5 0.1 1.0 0.1 0.0 90.0 3 e
"""


def test_reads_type_token(tmp_path):
    rows = petgem.readSourcesText(write(tmp_path / "s.txt", TYPED))
    assert rows.shape == (4, 10)
    assert rows[:, 8].tolist() == [1, 1, 2, 3]
    assert rows[:, 9].tolist() == [2, 2, 1, 0]


def test_type_token_without_transmitter_column(tmp_path):
    rows = petgem.readSourcesText(write(tmp_path / "s.txt", "2.0\n0 0 0 1 1 0 0 m\n1 0 0 1 1 0 0 wire\n"))
    assert rows.shape == (2, 10)
    assert rows[:, 8].tolist() == [1, 2]
    assert rows[:, 9].tolist() == [1, 2]


def test_td_type_token(tmp_path):
    rows = petgem.readTdSourcesText(write(tmp_path / "s.txt", "0 0 0 1 1 90 0 1 magnetic\n"))
    assert rows.shape == (1, 10)
    assert rows[0, 9] == 1


@pytest.mark.parametrize("text, match", [
    ("2 0 0 0 1 1 0 0 1 loop\n", "unknown source type"),
    ("2 0 0 0 1 1 0 0 1 wire\n2 0 0 0 1 1 0 0 1\n", "every row or on none"),
])
def test_rejects_invalid_type(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        petgem.readSourcesText(write(tmp_path / "s.txt", text))


def test_wire_rows_of_a_polyline():
    rows = petgem.wireSourceRows([[0, 0, 0], [10, 0, 0], [10, 20, 0]], current=2.0, freq=5.0, transmitter=3)
    assert rows.shape == (2, 10)
    assert np.allclose(rows[:, 1:4], [[5, 0, 0], [10, 10, 0]])
    assert np.allclose(rows[:, 5], [10, 20])
    assert np.allclose(rows[:, 7], [0, 90])
    assert np.all(rows[:, 0] == 5.0) and np.all(rows[:, 4] == 2.0)
    assert np.all(rows[:, 8] == 3) and np.all(rows[:, 9] == petgem.SOURCE_TYPES["wire"])


def test_wire_rows_of_a_closed_loop_have_zero_net_moment():
    square = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    rows = petgem.wireSourceRows(square, closed=True)
    assert rows.shape == (4, 10)
    az = np.radians(rows[:, 7])
    assert np.allclose([np.sum(rows[:, 5] * np.cos(az)), np.sum(rows[:, 5] * np.sin(az))], 0.0)


def test_rejects_repeated_vertices():
    with pytest.raises(ValueError, match="repeated vertices"):
        petgem.wireSourceRows([[0, 0, 0], [0, 0, 0]])


def test_bundle_holds_source_type(tmp_path):
    unit_cube_case(tmp_path)
    write(tmp_path / "sources.txt", TYPED)
    preprocess(tmp_path)
    bundle = petgem.readBundle(str(tmp_path / "input.h5"))
    assert bundle["type"].tolist() == [2, 2, 1, 0]
    assert bundle["transmitter"].tolist() == [0, 0, 1, 2]


def test_magnetic_dipoles_reject_layered_background(tmp_path):
    unit_cube_case(tmp_path)
    write(tmp_path / "sources.txt", TYPED)
    with pytest.raises(ValueError, match="magnetic dipoles need"):
        preprocess(tmp_path, background_layers_file="layers.txt")


def test_source_entries_follow_first_appearance():
    rows = np.array([[10.0] + [0] * 7 + [2], [1.0] + [0] * 7 + [1], [10.0] + [0] * 7 + [2],
                     [10.0] + [0] * 7 + [1], [1.0] + [0] * 7 + [1]])
    entry, freqs = petgem.sourceEntries(rows)
    assert entry.tolist() == [0, 1, 0, 2, 1]
    assert freqs.tolist() == [10.0, 1.0, 10.0]


def test_source_entries_without_transmitter_column():
    entry, freqs = petgem.sourceEntries(np.array([[1.0] + [0] * 7, [2.0] + [0] * 7]))
    assert entry.tolist() == [0, 1]
    assert freqs.tolist() == [1.0, 2.0]
