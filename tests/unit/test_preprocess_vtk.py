"""VTK view and conductivity summary of preprocess.py (-output_vtk)."""
import os
import re
import sys

import meshio
import numpy as np
import pytest

UTILS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "utils")
sys.path.insert(0, UTILS)
import functions as petgem  # noqa: E402

# Data types accepted by vtkDataReader (legacy VTK reader of ParaView).
LEGACY_TYPES = {"bit", "unsigned_char", "char", "unsigned_short", "short", "unsigned_int",
                "int", "unsigned_long", "long", "float", "double", "vtkIdType",
                "vtktypeint64", "vtktypeuint64", "string"}

POINTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=float)
CELLS = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int64)
SIGMA = np.array([[0.01, 0.01, 0.01], [1.0, 1.0, 0.5]])
MATERIALS = np.array([0, 1], dtype=np.int64)


def legacy_types(path):
    """Data types named in the headers of a legacy VTK file."""
    types = []
    with open(path, "rb") as f:
        for raw in f:
            line = raw.decode("ascii", errors="ignore").split()
            if len(line) >= 2 and line[0] in ("POINTS", "OFFSETS", "CONNECTIVITY"):
                types.append(line[-1])
            elif len(line) == 4 and re.fullmatch(r"\d+", line[1]) and re.fullmatch(r"\d+", line[2]):
                types.append(line[3])
    return types


def read_with_vtk(path):
    """Cell arrays read by VTK, or None when the vtk module is absent."""
    try:
        from vtkmodules.vtkIOLegacy import vtkUnstructuredGridReader
        from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
        from vtkmodules.vtkCommonCore import vtkObject
    except ImportError:
        return None
    vtkObject.GlobalWarningDisplayOff()
    reader = vtkUnstructuredGridReader() if path.endswith(".vtk") else vtkXMLUnstructuredGridReader()
    reader.SetFileName(path)
    reader.Update()
    cd = reader.GetOutput().GetCellData()
    return sorted(cd.GetArrayName(i) for i in range(cd.GetNumberOfArrays()))


@pytest.mark.parametrize("suffix", [".vtk", ".vtu"])
def test_vtk_view_readable(tmp_path, suffix):
    path = str(tmp_path / f"model{suffix}")
    petgem._writeVTKFields(CELLS, POINTS, SIGMA, MATERIALS.astype(np.int32), path)

    if suffix == ".vtk":
        unknown = set(legacy_types(path)) - LEGACY_TYPES
        assert not unknown, f"types rejected by the legacy VTK reader: {unknown}"

    mesh = meshio.read(path)
    assert mesh.cells[0].type == "tetra"
    np.testing.assert_array_equal(mesh.cells[0].data, CELLS)
    np.testing.assert_allclose(mesh.cell_data["sigma_z"][0], SIGMA[:, 2])
    np.testing.assert_array_equal(mesh.cell_data["materials_id"][0], MATERIALS)

    arrays = read_with_vtk(path)
    if arrays is not None:
        assert arrays == ["materials_id", "sigma_x", "sigma_y", "sigma_z"]


def test_conductivity_summary_lists_few_values(capsys):
    conductivity = SIGMA[[0, 1, 1]]
    petgem._printConductivitySummary(conductivity)
    out = capsys.readouterr().out
    assert "2 distinct" in out
    assert "0.01 0.01 0.01" in out and "(1 cells)" in out
    assert "1 1 0.5" in out and "(2 cells)" in out


def test_conductivity_summary_isotropic_single_column(capsys):
    petgem._printConductivitySummary(np.full((4, 3), 0.25))
    out = capsys.readouterr().out
    assert "1 distinct" in out
    assert re.search(r"^\s+0\.25\s+\(4 cells\)$", out, re.M)


def test_conductivity_summary_range_for_many_values(capsys):
    n = petgem.SIGMA_LIST_MAX + 5
    values = np.logspace(-3, 1, n)
    petgem._printConductivitySummary(np.repeat(values[:, None], 3, axis=1))
    out = capsys.readouterr().out
    assert f"{n} distinct" in out
    assert "sigma    range        : [0.001, 10]" in out
    assert "cells)" not in out
