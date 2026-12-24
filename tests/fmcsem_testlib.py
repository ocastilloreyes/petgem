"""Plain helpers shared by the test suite (no pytest dependency).

conftest.py puts this directory on sys.path, so fixtures and test modules
import from here (``from fmcsem_testlib import ORDERS, ...``).
"""
import os
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIT_CUBE = REPO_ROOT / "examples" / "fm_csem_unit_cube"
#: Generated fm.csem input bundle (built into the case's outputs/ by preprocess).
INPUT_BUNDLE = UNIT_CUBE / "outputs" / "input.h5"
CSRC = REPO_ROOT / "tests" / "csrc"

#: All orders validated at the FE-core level (levels 1-3, fast C harnesses).
ORDERS = [1, 2, 3, 4, 5, 6]

#: Orders validated end-to-end through the fm.csem pipeline (levels 4-5).
#: Every dof entity class: edge (p1), face (p2), interior (p3).
PIPELINE_ORDERS = [1, 2, 3]

#: Committed golden references (exact LU solves of the current code).
REFERENCE_DIR = UNIT_CUBE / "reference"

#: C harness -> production sources it links against.
HARNESS_SOURCES = {
    "test_basis":    ["fe_nedelec.c", "fe_nodal.c"],
    "test_dofs":     ["fe_nedelec.c", "fe_nodal.c"],
    "test_elements": ["fem.c", "fe_nedelec.c", "fe_nodal.c"],
    "test_boundary": ["grid.c", "common.c", "constants.c", "fem.c", "fe_nedelec.c", "fe_nodal.c", "trace.c"],
    "test_mt1d":     ["mt.c", "mt_transfer.c", "io.c", "receiver_interp.c", "assembly.c", "grid.c", "common.c",
                      "constants.c", "fem.c", "fe_nedelec.c", "fe_nodal.c", "trace.c"],
    "test_mt_rhs":   ["mt.c", "mt_transfer.c", "io.c", "receiver_interp.c", "assembly.c", "grid.c", "common.c",
                      "constants.c", "fem.c", "fe_nedelec.c", "fe_nodal.c", "trace.c"],
    "test_csem_layered": ["csem_layered.c"],
    "test_csem_background": ["csem_primary.c", "csem_layered.c", "csem.c", "csem_source.c", "solver.c", "assembly.c", "receiver_interp.c",
                             "grid.c", "io.c", "common.c", "constants.c", "fem.c", "fe_nedelec.c", "fe_nodal.c", "trace.c"],
    "test_csem_primary": ["csem_primary.c", "csem_layered.c", "csem.c", "csem_source.c", "solver.c", "assembly.c", "receiver_interp.c",
                          "grid.c", "io.c", "common.c", "constants.c", "fem.c", "fe_nedelec.c", "fe_nodal.c", "trace.c"],
    "test_teams":   ["teams.c", "common.c", "constants.c"],
    "test_tasks":    ["tasks.c"],
    "test_trace":    ["trace.c"],
    "test_smoother": ["inversion_smoother.c", "grid.c", "common.c", "constants.c", "fem.c", "fe_nedelec.c", "fe_nodal.c", "trace.c"],
}

#: Field components in a responses file.
FIELD_COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")

#: Direct LU (MUMPS).
DIRECT_SOLVER = ["-dm_mat_type", "aij", "-ksp_type", "preonly", "-pc_type", "lu",
                 "-pc_factor_mat_solver_type", "mumps", "-ksp_error_if_not_converged"]


def find_binary(name, env_var):
    """Path of a kernel binary: $env_var, build/<name>, ./<name> or PATH; None if absent."""
    env = os.environ.get(env_var)
    candidates = ([Path(env)] if env else []) + [REPO_ROOT / "build" / name, REPO_ROOT / name]
    which = shutil.which(name)
    if which:
        candidates.append(Path(which))
    return next((candidate for candidate in candidates if candidate.exists()), None)


def mpi_launch(nprocs):
    """mpirun prefix for nprocs ranks; empty for one rank unless PETGEM_SERIAL_MPIRUN is set."""
    n = int(nprocs) if nprocs else 1
    return ["mpirun", "-n", str(n)] if n > 1 or os.environ.get("PETGEM_SERIAL_MPIRUN") else []


def run_kernel(binary, args, nprocs=None):
    """Run a kernel binary (under mpirun when nprocs > 1) from the repo root."""
    launch = mpi_launch(nprocs)
    return subprocess.run(launch + [str(binary), *args], capture_output=True, text=True,
                          timeout=900, cwd=str(REPO_ROOT))


def petsc_paths():
    """Return (mpicc, petsc_dir, petsc_arch) or None if the toolchain is absent."""
    petsc_dir = os.environ.get("PETSC_DIR")
    petsc_arch = os.environ.get("PETSC_ARCH", "")
    if not petsc_dir:
        return None
    cc = Path(petsc_dir) / petsc_arch / "bin" / "mpicc"
    if not cc.exists():
        found = shutil.which("mpicc")
        if not found:
            return None
        cc = Path(found)
    return str(cc), petsc_dir, petsc_arch


def build_harness(name, outdir):
    """Compile one C harness against the unchanged production sources.

    Returns (exe_path, "") on success or (None, stderr) on failure.
    """
    paths = petsc_paths()
    if paths is None:
        return None, "no PETSc toolchain"
    cc, petsc_dir, petsc_arch = paths
    exe = Path(outdir) / name
    inc = ["-I", str(REPO_ROOT / "include"), "-I", str(CSRC),
           "-I", f"{petsc_dir}/include", "-I", f"{petsc_dir}/{petsc_arch}/include"]
    lib = [f"-L{petsc_dir}/{petsc_arch}/lib",
           f"-Wl,-rpath,{petsc_dir}/{petsc_arch}/lib", "-lpetsc", "-lhdf5", "-lm"]
    cmd = [cc, "-Wall", "-O2", *inc, str(CSRC / f"{name}.c"),
           *[str(REPO_ROOT / "src" / source) for source in HARNESS_SOURCES[name]], *lib, "-o", str(exe)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return None, proc.stderr
    return exe, ""


def run_harness(exe, order, nprocs=1):
    """Run a compiled harness for one order; return the CompletedProcess."""
    cmd = [*mpi_launch(nprocs), str(exe), str(order)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120)


def load_fields(h5py, path, group="fields"):
    """Return {'Ex': complex ndarray, ...} of /sources/src1/<group> of a responses file.

    Each dataset is (n_recv, 2) = (real, imag) from a PETSc complex Vec.
    """
    import numpy as np
    out = {}
    with h5py.File(str(path), "r") as f:
        g = f[f"/sources/src1/{group}"]
        for comp in FIELD_COMPONENTS:
            a = np.asarray(g[comp])
            out[comp] = a[:, 0] + 1j * a[:, 1]
    return out


def parse_grid_stats(stdout):
    """Extract the '<label> = <int>' rows of the Mesh and FEM space sections (grouped thousands ok).

    Returns a dict of the numeric fields relevant to assembly verification
    (vertices, edges, faces, cells, dofs per edge / face / cell interior and per
    cell, global dofs). Missing keys are absent.
    """
    import re
    labels = {
        "Number of vertices": "vertices", "Number of edges": "edges",
        "Number of faces": "faces", "Number of cells": "cells",
        "Basis order": "order", "Global dofs": "dofs",
    }
    stats = {}
    for line in stdout.splitlines():
        if "=" not in line:
            continue
        lhs, rhs = line.split("=", 1)
        label = lhs.strip()
        if label == "Edge / face / int. dofs":
            m = re.match(r"\s*(\d+) / (\d+) / (\d+) \((\d+) per cell\)", rhs)
            if m:
                stats.update(zip(("dof_edge", "dof_face", "dof_volume", "dof_cell"), map(int, m.groups())))
        elif label in labels:
            digits = re.sub(r"[^\d-]", "", rhs)   # strip thousands spaces/commas
            if digits:
                stats[labels[label]] = int(digits)
    return stats


#: Datasets of a bundle's /sources group, with their width per dipole.
SOURCE_DATASETS = {"freq": 1, "position": 3, "current": 1, "length": 1, "dipAngle": 1, "azimuthAngle": 1}


def split_sources(h5py, src, dst, parts=2):
    """Copy bundle src to dst with every dipole split into `parts` grouped dipoles.

    Each dipole becomes `parts` dipoles at the same position with length / parts,
    all in the transmitter of the original dipole (/sources/transmitter), so the
    responses of dst equal those of src.
    """
    import numpy as np
    shutil.copy(src, dst)
    with h5py.File(str(dst), "r+") as f:
        g = f["sources"]
        n = g["current"].shape[0]
        for name, width in SOURCE_DATASETS.items():
            a = np.asarray(g[name]).reshape(n, width, -1)
            a = np.repeat(a, parts, axis=0)
            if name == "length":
                a = a / parts
            attrs = dict(g[name].attrs)
            del g[name]
            g.create_dataset(name, data=a.reshape(n * parts * width, -1))
            g[name].attrs.update(attrs)
        tx = np.zeros((n * parts, np.asarray(g["current"]).shape[1]))
        tx[:, 0] = np.repeat(np.arange(n), parts)
        g.create_dataset("transmitter", data=tx)
        g["transmitter"].attrs.update(dict(g["current"].attrs))
    return n


def write_source_rows(h5py, src, dst, rows):
    """Copy bundle src to dst with /sources replaced by `rows`.

    rows: (N, 10) array, columns freq x y z current length dip azimuth
    transmitter type, transmitter 0-based and type a CsemSourceType code.
    """
    import numpy as np
    rows = np.asarray(rows, dtype=float).reshape(-1, 10)
    shutil.copy(src, dst)
    columns = {"freq": [0], "position": [1, 2, 3], "current": [4], "length": [5], "dipAngle": [6], "azimuthAngle": [7],
               "transmitter": [8], "type": [9]}
    with h5py.File(str(dst), "r+") as f:
        g = f["sources"]
        attrs = dict(g["current"].attrs)
        for name in list(g):
            del g[name]
        for name, cols in columns.items():
            data = np.zeros((rows.shape[0] * len(cols), 2))
            data[:, 0] = rows[:, cols].reshape(-1)
            g.create_dataset(name, data=data)
            g[name].attrs.update(attrs)
    return rows.shape[0]
