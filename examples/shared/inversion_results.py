"""Readers of im.csem results shared by the example analyzers (im_csem_block, im_csem_checkerboard)."""
import base64
import glob
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

try:
    import h5py
except ModuleNotFoundError:
    h5py = None


_VTK_TYPES = {"Float64": "<f8", "Float32": "<f4", "Int64": "<i8", "Int32": "<i4",
              "UInt64": "<u8", "UInt32": "<u4", "UInt8": "u1"}


def vtu_array(da, header_type="UInt32"):
    """Values of a VTU DataArray, format ascii or inline binary (base64, uncompressed)."""
    if da.get("format", "ascii") == "ascii":
        return np.array(da.text.split(), dtype=float)
    hsize = 8 if header_type == "UInt64" else 4
    raw = base64.b64decode("".join(da.text.split()))
    nbytes = int(np.frombuffer(raw[:hsize], dtype="<u8" if hsize == 8 else "<u4")[0])
    data = raw[hsize:hsize + nbytes]
    return np.frombuffer(data, dtype=_VTK_TYPES[da.get("type")]).astype(float)


def read_vtu_piece(filename):
    """(Piece element, reader of its DataArrays) of a VTU file."""
    root = ET.parse(filename).getroot()
    header_type = root.get("header_type", "UInt32")
    return root.find(".//Piece"), lambda da: vtu_array(da, header_type)


def parse_vtu_model(run_dir):
    """Combine all VTU pieces of the highest-iteration snapshot into
    (centroid_xyz, rho, volume) arrays over every cell."""
    # Accepted layouts: snapshots/iterNNNN_rRRRR.vtu, <stem>_snapshots/model_iterNNNN_rRRRR.vtu
    # and <stem>_iterNNNNN_pRRRR.vtu.
    vtus = (glob.glob(os.path.join(run_dir, "snapshots", "iter*_r*.vtu"))
            + glob.glob(os.path.join(run_dir, "*_snapshots", "*iter*_r*.vtu"))
            + glob.glob(os.path.join(run_dir, "*_iter*_p*.vtu")))
    if not vtus:
        sys.exit(f"ERROR: no VTU snapshots found under {run_dir} "
                 f"(looked for snapshots/iter*_r*.vtu and the two older layouts)")
    # Matches "iter0103_r0000.vtu" and "..._iter00096_p0110.vtu"
    rank_re = re.compile(r"iter0*(\d+)_[pr]\d+\.vtu$")
    iters = {int(rank_re.search(name).group(1)) for name in vtus}
    last = max(iters)
    pieces = sorted(name for name in vtus
                    if int(rank_re.search(name).group(1)) == last)
    cx, cy, cz, rho, vol = [], [], [], [], []
    for fn in pieces:
        piece, _txt = read_vtu_piece(fn)
        pts = _txt(piece.find("./Points/DataArray")).reshape(-1, 3)
        conn = offs = rr = None
        for da in piece.find("./Cells"):
            if da.get("Name") == "connectivity":
                conn = _txt(da).astype(int)
            elif da.get("Name") == "offsets":
                offs = _txt(da).astype(int)
        for da in piece.find("./CellData"):
            if da.get("Name") == "rho":
                rr = _txt(da)
        start = 0
        for j, off in enumerate(offs):
            v = pts[conn[start:off]]
            start = off
            c = v.mean(axis=0)
            cx.append(c[0]); cy.append(c[1]); cz.append(c[2])
            rho.append(rr[j])
            vol.append(abs(np.dot(v[1] - v[0],
                                  np.cross(v[2] - v[0], v[3] - v[0]))) / 6.0)
    return (np.array(cx), np.array(cy), np.array(cz),
            np.array(rho), np.array(vol), last)


def read_convergence(run_dir):
    """Return (rms0, rms_final, iterations, evaluations, reason).

    ``iterations`` is the number of accepted L-BFGS steps and ``evaluations`` the
    number of objective-gradient evaluations (the length of ``rms_history``).
    ``iterations`` is None for files without ``num_objgrad_evaluations``.
    """
    if h5py is None:
        return (None, None, None, None, None)
    # The result file is the HDF5 in run_dir that holds /rms_history
    hit = None
    for cand in sorted(glob.glob(os.path.join(run_dir, "*.h5"))):
        try:
            with h5py.File(cand, "r") as h:
                if "rms_history" in h:
                    hit = cand
                    break
        except OSError:
            continue          # not a readable HDF5 file
    if hit is None:
        return (None, None, None, None, None)
    with h5py.File(hit, "r") as h:
        rms = np.asarray(h["rms_history"])[:, 0] if "rms_history" in h else None
        it = h.attrs.get("num_iterations")
        ev = h.attrs.get("num_objgrad_evaluations")
        reason = h.attrs.get("convergence_reason")
        if isinstance(reason, bytes):
            reason = reason.decode()
    if ev is None:          # older files: num_iterations holds the evaluations
        it, ev = None, it
    if rms is None:
        return (None, None, it, ev, reason)
    return (float(rms[0]), float(rms[-1]), it, ev, reason)
